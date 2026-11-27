// ============================================================================
// spec_generate.hpp —— 把投机解码接进生成循环（self-speculative）
//
// ============================================================================
// 一、为什么只能用 self-speculative
// ============================================================================
//
// UD-IQ1_S 这个 GGUF 里**没有任何 DSpark 权重**：层 37-39 只有普通 MoE
// 张量，没有 draft head。所以不可能做「独立 draft 模型」，
// 只能让主模型自己猜 k 个 token，再用前向验证。
//
// ============================================================================
// 二、为什么回退必须用「独立验证器实例」
// ============================================================================
//
//   方案 A「验证前存 KV 快照」：**做不到**。
//     Transformer 持有 caches_ / block_workspaces_ / token_ids_，
//     全部 private，且 transformer.hpp 没有暴露任何访问器或 reset。
//     不改核心文件就无法读取、更无法恢复。
//
//   方案 C「用引擎的 reset/回滚能力」：**引擎没有这个能力**。
//     Transformer 只有 load / forward_token / generate / prefill；
//     LayerKvCache 只有 clear()（全清），没有「回退到第 p 个位置」。
//     另有几处不可逆的跨步状态：
//       1. block_workspaces_[l].index_k_table  —— 只增不删
//       2. compress_ws.filled / kv_state       —— compressor 组内游标
//       3. Transformer::token_ids_             —— engram 压缩 token 序列
//     所以「先跑 k 个候选再重算」在数值上做不到逐位无损。
//
//   方案 B（本文件采用）：**用同一个 GgufLoader 再开一个独立 Transformer
//     实例当验证器**。验证器有自己一份 caches_ / workspaces_ / token_ids_，
//     跑完就析构，天然等价于「回滚到 fork 点」，且**一个字都不用改核心文件**。
//
//     代价是每轮验证要重新 load 一次（同一 mmap，不重读文件）。
//     所以 verify_max_seq_len 可以裁小它，且 enable_verify=false 时完全免费。
//
// ============================================================================
// 三、无损性怎么保证（这是本设计的核心）
// ============================================================================
//
//   ★ out 里的每个 token 都是对**主模型** forward_token 的 logits 做
//     sample() 的结果。验证器的 argmax 从不直接进入 out。
//
//   ★ 一轮的流程（草稿引导，主模型裁定）：
//       把 draft[0] 喂给主模型 → sample() 得到 next
//         next == draft[0] → 命中：generate 也会喂同一个 token，state 一致，
//                            继续喂 draft[1]
//         next != draft[0] → 失配：next 就是纠正 token，本轮结束
//     与 generate 的唯一差别是「喂了哪个 token」；命中时喂的就是 generate
//     自己会喂的那个，失配时立刻停下，所以两条路径的主模型 state 逐位相同。
//
//   ★ 验证器实例只用于**统计**（草稿命中率 / 分叉检测），
//     它的结果从不写进输出。所以即使验证器算错也不影响正确性。
//
//   收益的现实定位：draft 命中时**省掉的是**「本来要在该位置做一次带 logits
//   的 decode 前向」。命中 h 个 token 就省 h 次主模型前向。验证器的载入成本
//   是额外开销，所以净收益 = 节省的前向 × 单次前向耗时 − 验证器载入成本；
//   后者实测见报告。enable_verify=false 时验证器零成本，只统计草稿命中。
//
// ============================================================================
// 四、接口
// ============================================================================
//
//   SpecGenerator gen(model, cfg);
//   gen.attach_loader(&loader, params);      // 想用验证器时必须
//   gen.spec_generate(prompt, n, sample_cfg, seed, &out, &error);
//
//   out 与 model.generate(prompt, n, {temperature=0}, seed, &out2) 完全相同。
//
// 纯逻辑部分（不依赖模型）单独导出，便于单测：
//   plan_round(draft, target_argmax, committed) → 一轮验证的接受/纠正决策
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "sampling.hpp"
#include "spec_decode.hpp"
#include "transformer.hpp"

namespace dsv41 {

/// 生成循环的驱动方式
enum class SpecGenerateMode : uint8_t {
    /// 主序列走普通逐 token 贪心，草稿只用于统计命中率（无损，默认）
    Greedy = 0,
    /// 主序列用 sample()（temperature>0 时可用），草稿用贪心验证
    Sampling = 1,
};

/// spec_generate 的运行参数
struct SpecGenConfig {
    /// 投机参数（草稿策略、k、n-gram 阶数）
    SpecConfig spec;

    /// 驱动方式
    SpecGenerateMode mode = SpecGenerateMode::Greedy;

    /// 是否真的创建验证器实例。
    ///
    /// 关掉时（false）只做草稿统计、完全不碰验证器，
    /// 用于「不想付载入成本」的场景，也方便对照实验。
    /// 关掉**不影响无损性**：输出始终由主模型决定。
    bool enable_verify = true;

    /// 验证器实例的窗口上限。0 = 与主模型相同。
    ///
    /// 验证器是全新实例，窗口只需覆盖「ctx + 草稿」，裁小可省
    /// index_k 表与 KV 缓存的分配。设 0 表示不做裁剪。
    int64_t verify_max_seq_len = 0;

    /// 验证器实例是否使用 GPU 常驻权重。
    ///
    /// 默认 **false**（纯 CPU）。原因（本机实测）：
    ///   Transformer::load 里每个实例都会自己做 GpuWeightStore::init，
    ///   把整份权重再上传一遍。权重 ≈ 7.7 GiB 而卡只有 8 GiB，
    ///   第二个实例要么抢不到显存、要么让两个实例都反复换入换出，
    ///   实测开启后一轮验证 10 分钟都跑不完，比它省下的前向还贵。
    /// 关掉后验证器纯 CPU（mmap 直读，不需要上传），
    /// 而且它只需要覆盖 ctx 的那一小段，正确性完全不受影响 ——
    /// 验证器本来就不参与输出，只用来统计命中率/一致性。
    bool verifier_use_gpu = false;

    /// 验证器实例的 engram 缓存预算（字节）。0 = 用主模型的设置。
    ///
    /// 验证器只需要跑很短的一段，没必要给它 1 GiB 的 LRU cache。
    int64_t verifier_engram_cache_bytes = 0;
};

/// 一轮验证的决策结果（纯逻辑，便于单测）
struct RoundPlan {
    /// 接受了几步步长（0 = 第一个候选就错）
    int32_t accepted = 0;
    /// 这一轮是否踩到了「被验证的前缀与主序列不一致」的硬失败
    bool mismatch = false;
    /// 这一轮消耗的候选数
    int32_t proposed = 0;
};

/// 纯逻辑：给定草稿与「验证器各位置的 argmax」，决定接受多少步。
///
/// draft:         草稿 token
/// target_argmax: 验证器在 fork 点之后各位置的 argmax，长度 <= draft.size()
/// committed:     主序列在 [fork_pos, fork_pos+committed.size()) 已产出的 token
///
/// 返回的 accepted = min(匹配长度, committed.size(), draft.size())。
RoundPlan plan_round(const std::vector<int32_t>& draft,
                     const std::vector<int32_t>& target_argmax,
                     const std::vector<int32_t>& committed);

/// 辅助：最长公共前缀长度
int32_t common_prefix_len(const std::vector<int32_t>& a,
                          const std::vector<int32_t>& b);

/// 一轮的位置预算（纯逻辑，便于单测，见 tools/test_spec_budget.cpp）
///
/// 不变量：一轮最多产出 n_kept 个 token，最多做 n_kept-1 次主模型前向
///         （最后一个 token 不需要前向），因此 pos 最多前进 n_kept-1。
struct BudgetPlan {
    /// 本轮最多能产出几个 token
    int32_t n_kept = 0;
    /// 交给草稿引导的步数（0 = 本轮走普通解码）
    int32_t take = 0;
    /// 剩余窗口位置数 = max_seq - pos
    int64_t room = 0;
};

/// 计算一轮的预算（spec_generate 的实现也调用它，保证只有一份逻辑）。
///
/// n_generate: 总生成数
/// g:          已生成数
/// draft_size: 草稿器提出的 token 数
/// max_seq:    窗口
/// pos:        主模型当前已处理到的位置（下一次 forward_token 的 pos）
///
///   room   = max_seq - pos              （剩余窗口）
///   n_kept = min(n_generate - g, room)
///   take   = min(draft_size, n_kept)
///
/// ★ 收益的诚实说明（实测 + 推导，别再写成"命中就省"）：
///
///   本引擎的 forward_token 只能**一个 token 一个 position**，没有批量前向。
///   因此"验证 k 个草稿"必须做 k 次前向，与普通解码做 k 次前向**完全等价**。
///   草稿唯一能改变的是"喂给主模型的是哪个 token"，并不能减少前向次数。
///
///   推导（take 步全命中）：
///     产出 take+1 个 token（补采 1 个），消耗 take 次前向
///     baseline 产出 take+1 个 token，消耗 take 次前向（最后一个不需前向）
///     → 净省 0
///   这就是 test_spec_budget 里「全命中 8 次 vs baseline 9 次」的真实来源：
///   那 1 次的差来自「最后一个 token 不需要前向」这一边界，而不是投机。
///
///   结论（写进报告）：**在只有逐 token forward_token 的引擎上，
///   自投机无法减少前向次数**。要拿到收益，必须让引擎提供
///   (a) 批量前向（一次喂 k 个 token），或
///   (b) KV 回滚（先跑 k 个再回退）。
///   两者都要改核心文件，已按硬约束停手。
///
///   本实现的价值因此定位为：**无损的正确性框架 + 可信的命中率度量**，
///   以及一个「一旦引擎支持批量前向就能直接受益」的接线点。
BudgetPlan plan_budget(int32_t n_generate, int32_t g, int32_t draft_size,
                       int64_t max_seq, int64_t pos);

/// 投机生成器的统计。
///
/// 与 SpecStats 的区别：这里额外记录「主模型前向次数」，
/// 因为自投机真正省下的是主模型的前向次数，不是草稿数。
struct SpecGenStats {
    /// 草稿器提出过多少个 token（含预算裁剪掉的）
    int64_t draft_proposed = 0;
    /// 其中真正被主模型验证了的（预算裁剪后）
    int64_t draft_verified = 0;
    /// 因预算（剩余 n_generate / 窗口）没被验证就丢弃的
    int64_t draft_unchecked = 0;
    /// 主模型实际产出的 token 中，与草稿一致（命中）的个数
    int64_t draft_accepted = 0;
    /// 验证器自己的 argmax 判定出的命中数（应与 draft_accepted 吻合；
    /// 差异说明两个实例数值分叉）
    int64_t verifier_argmax_hits = 0;
    /// 跑了几轮验证
    int64_t verify_calls = 0;
    /// 没草稿可用 / 验证器不可用的轮数
    int64_t fallback_calls = 0;

    /// 主模型 forward_token 总次数（含 prefill）
    int64_t main_forwards = 0;
    /// 其中 prefill 的部分
    int64_t prompt_forwards = 0;
    /// 普通逐 token 解码需要的前向次数（baseline）
    int64_t baseline_forwards = 0;
    /// 省下的前向次数 = baseline - main
    int64_t forwards_saved = 0;
    /// 本次要求的生成数
    int64_t generated = 0;

    /// 草稿命中率 = 命中 / 已验证
    [[nodiscard]] double acceptance_rate() const noexcept {
        return draft_verified ? static_cast<double>(draft_accepted) /
                                    static_cast<double>(draft_verified)
                              : 0.0;
    }
    /// 验证器与主模型的判定一致率（分叉检测用）
    [[nodiscard]] double verifier_agreement() const noexcept {
        const double a = static_cast<double>(draft_accepted);
        const double b = static_cast<double>(verifier_argmax_hits);
        const double m = (a > b) ? a : b;
        return m > 0.0 ? ((a < b) ? a : b) / m : 1.0;
    }
    [[nodiscard]] std::string describe() const;
};

/// DSpark 草稿模型的超参（从 GGUF **KV 元数据**读出，不是张量）。
///
/// ★ 背景：GGUF 里确实存在 `deepseek41.dspark.*` 这一组键：
///     deepseek41.dspark.block_size          5
///     deepseek41.dspark.expert_count        128
///     deepseek41.dspark.expert_used_count   3
///     deepseek41.dspark.markov_rank         256
///     deepseek41.dspark.noise_token_id      128799
///     deepseek41.dspark.target_layers       [37, 38, 39]
///   （GSQ-RCO 版另有一套 deepseek41.dspark_target_layer_ids）
///
///   这说明 DSpark 是一个 **Markov + 小 MoE** 的草稿模型：
///   block_size=5 表示一次猜 5 个 token，128 专家选 3，Markov 秩 256，
///   noise_token_id 是草稿起始标记，target_layers 表示挂在层 37-39。
///
/// ★ 但是：**没有任何 `dspark*` 前缀的权重张量**（part1/part4 全张量名
///   扫过，均无）。没有权重就跑不了这个草稿模型，所以当前只能走
///   NgramDrafter 的 self-speculative 路线。
///
///   这些字段只用于**打印和留证**，让后来接手的人知道参数在哪、
///   以及为什么没实现。它们不参与任何解码决策。
struct DsparkMeta {
    int64_t block_size = 0;
    int64_t expert_count = 0;
    int64_t expert_used_count = 0;
    int64_t markov_rank = 0;
    int64_t noise_token_id = 0;
    std::vector<int64_t> target_layers;
    /// 元数据里是否存在 deepseek41.dspark.block_size
    bool present = false;
    /// 是否真的找到了草稿权重张量（当前恒为 false：GGUF 里没有）
    bool weights_present = false;

    /// 一行摘要，用于日志
    [[nodiscard]] std::string describe() const;
};

/// 从 loader 读取 DSpark 超参（只读元数据，不碰权重）。
DsparkMeta read_dspark_meta(const GgufLoader& loader);

/// 投机生成器
///
/// 持有：主模型的引用（不可改）、可复用的验证器参数、
///       NgramDrafter、SpecGenStats。
class SpecGenerator {
public:
    /// model 必须是已经 ready() 的主模型；它的权重不会被本类修改。
    SpecGenerator(Transformer* model, const SpecGenConfig& cfg);

    ~SpecGenerator();

    SpecGenerator(const SpecGenerator&) = delete;
    SpecGenerator& operator=(const SpecGenerator&) = delete;

    /// 绑定分片以便按需创建验证器。
    ///
    /// 必须在 spec_generate 之前调用（除非 enable_verify=false）。
    /// 只保存 loader 指针，不打开新文件。
    bool attach_loader(const GgufLoader* loader, const ModelParams& params,
                       std::string* error = nullptr);

    /// 生成入口。
    ///
    /// prompt:     输入 token（非空）
    /// n_generate: 生成多少个 token
    /// cfg:        采样配置（Greedy 模式下只用 repetition_penalty）
    /// seed:       采样种子（Greedy 模式下无影响）
    /// out:        输出，长度 = n_generate
    ///
    /// 返回 false 时 error 说明原因。
    bool spec_generate(const std::vector<int32_t>& prompt, int32_t n_generate,
                       const SampleConfig& cfg, uint64_t seed,
                       std::vector<int32_t>* out, std::string* error = nullptr);

    [[nodiscard]] const SpecGenStats& stats() const noexcept { return stats_; }

    /// 验证器总共被创建过几次（= 付出的载入次数）。
    [[nodiscard]] int64_t verifier_builds() const noexcept {
        return verifier_builds_;
    }

    /// 最近一次验证器失败的原文（成功则为空）
    [[nodiscard]] const std::string& last_verify_error() const noexcept {
        return last_verify_error_;
    }

    /// 最近一次的运行摘要
    [[nodiscard]] std::string describe() const;

private:
    /// 在主模型当前 logits 上做一次采样（复刻 generate 的 repetition 窗口）。
    /// 返回 -1 表示越界。
    int32_t sample_next(const std::vector<int32_t>& hist,
                        const SampleConfig& cfg, Rng* rng, int32_t vocab,
                        int32_t n_recent_max,
                        std::vector<int32_t>* recent);

    /// 跑一轮验证：把 ctx（fork 点之前的完整上下文）喂进验证器，
    /// 再在 fork 点之后喂 draft，收集每个位置的 argmax。
    ///
    /// argmax[j] 的语义 = 喂进 draft[0..j] 之后下一个 token 的 argmax，
    /// 所以 argmax[j] == draft[j+1] 表示草稿第 j+1 个 token 命中。
    bool verify_round(const std::vector<int32_t>& ctx,
                      const std::vector<int32_t>& draft,
                      std::vector<int32_t>* argmax_out, std::string* error);

    Transformer* model_ = nullptr;
    SpecGenConfig cfg_;
    SpecGenStats stats_;

    const GgufLoader* loader_ = nullptr;
    ModelParams params_;
    bool params_set_ = false;

    int64_t verifier_builds_ = 0;
    bool verifier_failed_ = false;
    std::string last_verify_error_;

    /// 主模型的 logits scratch
    std::vector<float> logits_;
    /// 验证器的 logits scratch（与主模型分开，避免互相踩）
    std::vector<float> scratch_logits_;

    /// fork 点之前的完整上下文（prompt + 已产出）
    std::vector<int32_t> ctx_;

    /// 本轮「若不投机、主模型会给出的下一个 token」。
    ///
    /// 用于判断草稿是否值得验证：草稿第一步命中它 → 走草稿路径；
    /// 否则直接把它当纠正 token 喂进去（这是普通解码的一次前向，
    /// 用于判定草稿前缀，而不是额外的开销）。
    int32_t pre_draft_next_ = -1;
};

}  // namespace dsv41
