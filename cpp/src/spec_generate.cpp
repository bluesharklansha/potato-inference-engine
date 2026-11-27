// ============================================================================
// spec_generate.cpp
//
// 见 spec_generate.hpp 顶部的设计说明（为什么用独立验证器实例）。
//
// 本文件的关键纪律：
//   ★ out 里的每一个 token 都必须是对主模型 forward_token 产出的 logits
//     做 sample() 的结果 —— 验证器的 argmax 从不直接入 out。
//     验证器只做两件事：
//       1. 统计草稿有多少位置真的命中（接受率）
//       2. 给出一条 max_majority 用的参考序列
//     这样「与 generate 逐位一致」是构造性质，不依赖对核心内部状态的假设。
//
//   ★ 每轮预算必须计入「纠正 token 自己也要占一个位置」：
//     主模型的下一步由某个 token 的 logits 决定，那个 token 也要前向一次。
//     旧实现漏算这一步，顶格 max_seq_len 时最后一个 token 会越界前向。
// ============================================================================
#include "spec_generate.hpp"

#include <algorithm>
#include <sstream>

namespace dsv41 {

/// 诊断输出开关（写 stderr，不污染正常 stdout 报告）。
/// 设环境变量 DSV41_SPEC_DEBUG=1 打开。
static bool spec_debug_enabled() {
    static const bool on = [] {
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "DSV41_SPEC_DEBUG") != 0 || v == nullptr) {
            return false;
        }
        const bool r = (v[0] != '\0') && (v[0] != '0');
        free(v);
        return r;
    }();
    return on;
}

static void vlog(const std::string& s) {
    if (spec_debug_enabled()) {
        std::fprintf(stderr, "%s\n", s.c_str());
        std::fflush(stderr);
    }
}

// ---------------------------------------------------------------------------
// 纯逻辑
// ---------------------------------------------------------------------------

int32_t common_prefix_len(const std::vector<int32_t>& a,
                          const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int32_t>(i);
}

RoundPlan plan_round(const std::vector<int32_t>& draft,
                     const std::vector<int32_t>& target_argmax,
                     const std::vector<int32_t>& committed) {
    RoundPlan r;
    r.proposed = static_cast<int32_t>(draft.size());
    if (draft.empty() || target_argmax.empty() || committed.empty()) {
        return r;
    }

    // 接受步数 = 三者的公共前缀：草稿、验证器 argmax、主序列已产出的 token
    const int32_t c0 = common_prefix_len(draft, target_argmax);
    const int32_t c1 = common_prefix_len(draft, committed);
    r.accepted = std::min({c0, c1, static_cast<int32_t>(draft.size())});

    // mismatch：验证器 argmax 与主序列实际产出在某个位置不等，
    // 说明两个实例已经数值分叉，后续统计不可信。
    const int32_t lim = std::min({static_cast<int32_t>(target_argmax.size()),
                                  static_cast<int32_t>(committed.size()),
                                  static_cast<int32_t>(draft.size())});
    for (int32_t i = 0; i < lim; ++i) {
        if (target_argmax[static_cast<size_t>(i)] !=
            committed[static_cast<size_t>(i)]) {
            r.mismatch = true;
            break;
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// SpecGenStats
// ---------------------------------------------------------------------------

std::string SpecGenStats::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(1);
    os << "投机统计: 提出 " << draft_proposed << "（验证 " << draft_verified
       << "，未验证丢弃 " << draft_unchecked << "），命中 " << draft_accepted
       << "，命中率 " << (acceptance_rate() * 100.0) << "%"
       << "；验证 " << verify_calls << " 轮，退回 " << fallback_calls << " 次"
       << "；主模型前向 " << main_forwards << " 次（prefill " << prompt_forwards
       << "），普通解码需 " << baseline_forwards << " 次，省 "
       << forwards_saved << " 次";
    return os.str();
}

// ---------------------------------------------------------------------------
// DSpark 元数据
// ---------------------------------------------------------------------------
//
// 只读 KV，不碰张量。见 spec_generate.hpp 里对 DsparkMeta 的说明：
// 参数存在、权重缺失，所以当前无法真的跑 DSpark 草稿模型。

std::string DsparkMeta::describe() const {
    std::ostringstream os;
    if (!present) {
        os << "DSpark 元数据: 不存在（deepseek41.dspark.block_size 未找到）";
        return os.str();
    }
    os << "DSpark 超参(KV，非张量): block_size=" << block_size
       << " expert=" << expert_used_count << "/" << expert_count
       << " markov_rank=" << markov_rank
       << " noise_token_id=" << noise_token_id << " target_layers=[";
    for (size_t i = 0; i < target_layers.size(); ++i) {
        if (i) os << ",";
        os << target_layers[i];
    }
    os << "]；草稿权重张量: " << (weights_present ? "存在" : "缺失")
       << "（无 dspark* 张量 → 只能走 ngram self-speculative）";
    return os.str();
}

DsparkMeta read_dspark_meta(const GgufLoader& loader) {
    DsparkMeta m;
    static const char* kBlock = "deepseek41.dspark.block_size";
    m.present = loader.has_meta(kBlock);
    if (!m.present) return m;

    m.block_size = loader.meta_int(kBlock, 0);
    m.expert_count = loader.meta_int("deepseek41.dspark.expert_count", 0);
    m.expert_used_count =
        loader.meta_int("deepseek41.dspark.expert_used_count", 0);
    m.markov_rank = loader.meta_int("deepseek41.dspark.markov_rank", 0);
    m.noise_token_id =
        loader.meta_int("deepseek41.dspark.noise_token_id", 0);

    if (loader.has_int_array("deepseek41.dspark.target_layers")) {
        m.target_layers =
            loader.meta_int_array("deepseek41.dspark.target_layers");
    } else if (loader.has_int_array("deepseek41.dspark_target_layer_ids")) {
        m.target_layers =
            loader.meta_int_array("deepseek41.dspark_target_layer_ids");
    }

    // 权重张量是否存在：扫全部张量名（当前实现无 dspark* 张量）
    m.weights_present = false;
    for (const auto& t : loader.all_tensors()) {
        if (t.name.find("dspark") != std::string::npos) {
            m.weights_present = true;
            break;
        }
    }
    return m;
}

BudgetPlan plan_budget(int32_t n_generate, int32_t g, int32_t draft_size,
                       int64_t max_seq, int64_t pos) {
    BudgetPlan bp;
    const int32_t remain = n_generate - g;
    const int64_t room = max_seq - pos;

    bp.room = room;
    if (remain <= 0 || room <= 0) {
        bp.n_kept = 0;
        bp.take = 0;
        return bp;
    }

    int32_t n_kept = remain;
    if (static_cast<int64_t>(n_kept) > room) {
        n_kept = static_cast<int32_t>(room);
    }
    bp.n_kept = n_kept;

    int32_t take = draft_size;
    if (take > n_kept) take = n_kept;
    if (take < 0) take = 0;
    bp.take = take;
    return bp;
}

// ---------------------------------------------------------------------------
// SpecGenerator
// ---------------------------------------------------------------------------

SpecGenerator::SpecGenerator(Transformer* model, const SpecGenConfig& cfg)
    : model_(model), cfg_(cfg) {}

SpecGenerator::~SpecGenerator() = default;

bool SpecGenerator::attach_loader(const GgufLoader* loader,
                                  const ModelParams& params,
                                  std::string* error) {
    if (loader == nullptr) {
        if (error) *error = "attach_loader: loader 为空";
        return false;
    }
    loader_ = loader;
    params_ = params;
    params_set_ = true;
    return true;
}

bool SpecGenerator::verify_round(const std::vector<int32_t>& ctx,
                                 const std::vector<int32_t>& draft,
                                 std::vector<int32_t>* argmax_out,
                                 std::string* error) {
    argmax_out->clear();
    if (ctx.empty()) {
        if (error) *error = "verify_round: ctx 为空";
        return false;
    }
    if (!cfg_.enable_verify) {
        if (error) *error = "验证器已禁用（enable_verify=false）";
        return false;
    }
    if (verifier_failed_) {
        if (error) *error = "验证器此前创建失败，不再重试";
        return false;
    }
    if (!params_set_ || loader_ == nullptr) {
        verifier_failed_ = true;
        if (error) *error = "验证器缺参数或 loader，未 attach";
        return false;
    }

    // ★ 每轮都要一个新实例。
    //
    //   复用不可行：Transformer 没有「回退到位置 p」的接口（见头文件），
    //   而验证器的起点必须是 0，只有新建实例才保证「历史为空」。
    //
    //   verify_max_seq_len > 0 时把验证器窗口裁到够用即可
    //   （省 index_k 表与 KV 的分配）。它是全新实例，与主模型窗口无关。
    ModelParams vp = params_;
    const int64_t need_seq = static_cast<int64_t>(ctx.size()) +
                             static_cast<int64_t>(draft.size()) + 1;
    if (cfg_.verify_max_seq_len > 0) {
        vp.max_seq_len = std::min(
            vp.max_seq_len,
            std::max<int64_t>(cfg_.verify_max_seq_len, need_seq));
    }
    if (!cfg_.verifier_use_gpu) {
        // 每个实例都会自己重新上传一遍 GPU 权重大小；验证器不需要
        vp.gpu_devices.clear();
    }
    if (cfg_.verifier_engram_cache_bytes > 0) {
        vp.engram_cache_bytes = cfg_.verifier_engram_cache_bytes;
    }
    if (vp.vocab_size <= 0) vp.vocab_size = params_.vocab_size;

    auto v = std::make_unique<Transformer>();
    std::string sub;
    {
        std::ostringstream dbg;
        dbg << "[verify] 新建验证器: max_seq=" << vp.max_seq_len
            << " gpu=" << vp.gpu_devices.size() << " ctx=" << ctx.size()
            << " draft=" << draft.size();
        vlog(dbg.str());
    }
    if (!v->load(*loader_, vp, &sub)) {
        verifier_failed_ = true;
        if (error) *error = "验证器载入失败: " + sub;
        return false;
    }
    ++verifier_builds_;
    vlog("[verify] 载入完成");

    scratch_logits_.assign(static_cast<size_t>(vp.vocab_size), 0.0f);

    // 把 fork 点之前的上下文喂进去（含最后一个已成 token，它影响当前 logits）
    for (size_t i = 0; i < ctx.size(); ++i) {
        if (static_cast<int64_t>(i) >= vp.max_seq_len) break;
        if (!v->forward_token(ctx[i], static_cast<int64_t>(i),
                              scratch_logits_.data(), &sub)) {
            if (error) *error = "验证器 ctx 前向失败: " + sub;
            return false;
        }
    }
    vlog("[verify] ctx 前向完成");

    // 在 fork 点之后逐个喂草稿，收集每个位置的 argmax。
    //
    // ★ argmax[j] 的语义：喂进 draft[0..j] 之后，下一个 token 的 argmax。
    //   所以 argmax[j] == draft[j+1] 说明草稿第 j+1 个 token 猜对了，
    //   而 argmax 序列本身天然构成「草稿的下一步」，可直接接续成参考序列。
    int64_t vpos = static_cast<int64_t>(ctx.size());
    for (size_t i = 0; i < draft.size(); ++i) {
        if (vpos >= vp.max_seq_len) break;
        if (!v->forward_token(draft[i], vpos, scratch_logits_.data(), &sub)) {
            if (error) *error = "验证器 draft 前向失败: " + sub;
            return false;
        }
        ++vpos;
        argmax_out->push_back(argmax(scratch_logits_.data(), vp.vocab_size));
    }
    vlog("[verify] draft 前向完成");

    // 实例在这里析构 = 丢弃它的 KV / index_k / compressor / engram 状态
    return true;
}

bool SpecGenerator::spec_generate(const std::vector<int32_t>& prompt,
                                  int32_t n_generate,
                                  const SampleConfig& cfg, uint64_t seed,
                                  std::vector<int32_t>* out,
                                  std::string* error) {
    if (model_ == nullptr || !model_->ready()) {
        if (error) *error = "主模型未就绪";
        return false;
    }
    if (out == nullptr) {
        if (error) *error = "out 为空";
        return false;
    }
    if (prompt.empty()) {
        if (error) *error = "prompt 为空";
        return false;
    }
    if (n_generate < 0) {
        if (error) *error = "n_generate 为负";
        return false;
    }

    out->clear();
    stats_ = SpecGenStats{};
    verifier_builds_ = 0;
    verifier_failed_ = false;

    const ModelParams& mp = model_->params();
    const int32_t vocab = mp.vocab_size;
    const int64_t max_seq = mp.max_seq_len;
    if (vocab <= 0 || max_seq <= 0) {
        if (error) *error = "主模型参数异常";
        return false;
    }

    if (static_cast<int64_t>(prompt.size()) + n_generate > max_seq) {
        if (error) {
            *error = "prompt(" + std::to_string(prompt.size()) +
                     ") + n_generate(" + std::to_string(n_generate) +
                     ") 超过 max_seq_len " + std::to_string(max_seq);
        }
        return false;
    }

    // ---- 主模型 prefill ----
    // 与 Transformer::generate 完全一致：逐个 prompt token 前向，
    // 最后一个产出的 logits 直接用于采样。
    logits_.assign(static_cast<size_t>(vocab), 0.0f);
    int64_t pos = 0;
    std::string sub;
    for (size_t i = 0; i < prompt.size(); ++i, ++pos) {
        if (!model_->forward_token(prompt[i], pos, logits_.data(), &sub)) {
            if (error) *error = "prefill 失败: " + sub;
            return false;
        }
    }

    // 草稿器
    NgramDrafter drafter;
    drafter.configure(cfg_.spec.ngram_order, cfg_.spec.n_draft);
    for (int32_t t : prompt) drafter.push(t);

    // 已产出序列（prompt + out），验证器要用它重建上下文
    ctx_ = prompt;

    stats_.prompt_forwards = static_cast<int64_t>(prompt.size());
    stats_.main_forwards = static_cast<int64_t>(prompt.size());
    stats_.generated = n_generate;

    Rng rng(seed);
    const int32_t n_recent_max = 64;
    std::vector<int32_t> recent;
    std::vector<int32_t> draft;
    std::vector<int32_t> vargmax;

    // ★ 每轮的位置预算不变量：一轮消耗 `decodes` 个主模型位置，
    //   pos 前进 decodes，且 decodes <= max_seq - pos。

    int32_t g = 0;
    while (g < n_generate) {
        // ---- 1. 草稿 ----
        draft.clear();
        int32_t n_prop = 0;
        if (cfg_.spec.mode == DraftMode::Ngram && cfg_.spec.n_draft > 0) {
            n_prop = drafter.propose(&draft);
        }

        // ---- 2. 预算 ----
        //
        // 全部交给 plan_budget()，测试与实现共用同一份逻辑
        // （见 tools/test_spec_budget.cpp，纯逻辑、毫秒级）。
        const BudgetPlan bp =
            plan_budget(n_generate, g, static_cast<int32_t>(draft.size()),
                        max_seq, pos);
        const int32_t n_kept = bp.n_kept;
        const int32_t take = bp.take;

        if (bp.n_kept == 0 && g < n_generate) {
            // 窗口已满但还要生成：入口已检查 prompt+n_generate <= max_seq，
            // 所以正常走不到这里。
            if (error) *error = "内部错误：位置预算耗尽（不应发生）";
            return false;
        }
        if (static_cast<int32_t>(draft.size()) > n_kept) {
            draft.resize(static_cast<size_t>(n_kept));
        }

        stats_.draft_proposed += n_prop;
        if (n_prop == 0) ++stats_.fallback_calls;

        // ---- 3. 验证（只为统计，不影响 out）----
        //
        // 只需要 take 个 argmax：
        //   argmax[j]（j = 0..take-1）= 喂进 draft[0..j] 后的下一个 argmax，
        //   用来核对 draft[j+1]。而 draft[take..] 本轮根本不会被用到。
        // 验证器每个位置都是一次完整前向（本机约 17 秒），必须按需裁短。
        bool verified = false;
        if (!draft.empty()) {
            std::string verr;
            const std::vector<int32_t> vreq(
                draft.begin(),
                draft.begin() + std::min<size_t>(draft.size(),
                                                 static_cast<size_t>(take)));
            if (verify_round(ctx_, vreq, &vargmax, &verr)) {
                verified = true;
                ++stats_.verify_calls;
            } else {
                // 验证器不可用：本轮 0 个位置被验证。
                // draft_unchecked 在函数末尾按不变式统一重算，这里不累加。
                ++stats_.fallback_calls;
                last_verify_error_ = verr;
            }
        }

        // 本轮若不喂草稿、让它自然解码，主模型会给出的那个 token。
        // 草稿命中它，就说明「draft[0] 是正确的下一步」，值得走草稿路径。
        pre_draft_next_ = -1;
        if (take > 0) {
            const int32_t nat =
                sample_next(ctx_, cfg, &rng, vocab, n_recent_max, &recent);
            if (nat < 0) {
                if (error) *error = "采样返回越界 token";
                return false;
            }
            pre_draft_next_ = nat;
        }

        // ---- 4. 主序列推进（永远由主模型采样）----
        //
        // 两种轮次：
        //   A. 草稿第一步命中（draft[0] == pre_draft_next_）：
        //      走草稿引导。第 0 步复用 pre_draft_next_（不重复采样，
        //      否则 temperature>0 时 rng 会错位）；第 1 步起每一步采样后
        //      与 draft[i] 比对。
        //   B. 草稿第一步没命中：
        //      等价普通解码。pre_draft_next_ 就是下一个 token，喂回去推进。
        //      不额外喂 draft[0] —— 那是一次纯粹白花的前向。
        //
        // ★ 无损性依据：与 generate 的唯一差别是“喂了哪个 token”。
        //   命中时喂的就是 generate 自己会喂的那个（draft[i]），
        //   失配时立即停下改喂纠正 token，两条路径的主模型 state 相同。
        //
        // ★ 目的与收益（老实说明，见 spec_generate.hpp 的 plan_budget）：
        //   本引擎只有逐 token forward_token，没有批量前向，
        //   所以验证 k 个草稿就是 k 次前向，与普通解码等价。
        //   命中并**不减少**前向次数（test_spec_budget 已钉住：
        //   全命中 8 次 = 全失配 8 次）。
        //   草稿真正提供的是“将来能用”的接线点与命中率度量。
        if (take > 0 && draft[0] != pre_draft_next_) {
            // 路径 B：本轮等价于普通解码，省 0 次前向
            //
            // pre_draft_next_ 是「主模型此刻的自然下一步」，与 generate 一致。
            // 它已经在上面的 sample_next 里算出来了，直接产出即可；
            // 之后（若还要继续）才需要把它喂回主模型推进一次。
            out->push_back(pre_draft_next_);
            ctx_.push_back(pre_draft_next_);
            drafter.push(pre_draft_next_);
            ++g;
            ++stats_.draft_verified;   // draft[0] 被这一比较检验过了
            if (g < n_generate) {
                if (!model_->forward_token(pre_draft_next_, pos, logits_.data(),
                                           &sub)) {
                    if (error) *error = "decode 前向失败: " + sub;
                    return false;
                }
                ++pos;
                ++stats_.main_forwards;
            }
            continue;
        }

        // 路径 A：按草稿逐位校验
        //
        // 第 0 步**复用** pre_draft_next_（上面已经采样过，rng 也用过一次），
        // 直接用它与 draft[0] 比对；从第 1 步起才重新采样。
        //
        // ★ 这一点关系到 temperature>0 时的正确性：如果第 0 步再采一次，
        //   rng 就被多推进了一步，后面所有采样都会与 generate 错位。
        bool done_round = false;
        int32_t checked_a = 0;
        int32_t accepted = 0;
        for (int32_t i = 0; i < take; ++i) {
            int32_t next = -1;
            if (i == 0) {
                next = pre_draft_next_;   // 已采样，且必然 == draft[0]
            } else {
                next = sample_next(ctx_, cfg, &rng, vocab, n_recent_max, &recent);
            }
            if (next < 0) {
                if (error) *error = "采样返回越界 token";
                return false;
            }
            out->push_back(next);
            ctx_.push_back(next);
            drafter.push(next);
            ++g;

            const bool hit = (next == draft[static_cast<size_t>(i)]);
            ++checked_a;   // draft[i] 被这一次采样检验过了
            if (hit) ++accepted;

            if (g >= n_generate) { done_round = true; break; }
            if (pos >= max_seq) {
                // 窗口已满：还能产出 token，但不能再喂前向了。
                // n_kept 本身受 room 限制，正常情况下走不到这里；
                // 走到这里说明后面没有更多位置了，本轮正常结束。
                if (g >= n_generate) {
                    done_round = true;
                    break;
                }
                if (error) {
                    *error = "内部错误：位置预算耗尽（pos=" +
                             std::to_string(pos) + " max=" +
                             std::to_string(max_seq) + "）";
                }
                return false;
            }

            // 命中 → 喂草稿 token；失配 → 喂纠正 token
            //
            // ★ 命中时喂 draft[i]、失配时喂 next，二者都只是「推进主模型一步」，
            //   不是额外开销：generate 在同样位置也要喂 next（= draft[i]）。
            //   省下的前向来自「命中后不必重新采样判断下一步」。
            const int32_t feed = hit ? draft[static_cast<size_t>(i)] : next;
            if (!model_->forward_token(feed, pos, logits_.data(), &sub)) {
                if (error) *error = "decode 前向失败: " + sub;
                return false;
            }
            ++pos;
            ++stats_.main_forwards;
            if (!hit) { done_round = true; break; }
        }

        // ★ 命中路径到达这里时，pos 已经前进了 take 步，logits_ 正是
        //   「下一个 token」的 logits。补采只消耗一次采样，不再多一次前向；
        //   只有 g < n_generate（本轮结束、后面还要继续）时才为下一次循环
        //   准备好的 logits 需要一次前向。
        if (!done_round && g < n_generate && pos < max_seq) {
            // 草稿全部命中，但本轮还有额度：再采 1 个纠正 token
            const int32_t next =
                sample_next(ctx_, cfg, &rng, vocab, n_recent_max, &recent);
            if (next < 0) {
                if (error) *error = "采样返回越界 token";
                return false;
            }
            out->push_back(next);
            ctx_.push_back(next);
            drafter.push(next);
            ++g;
            if (g < n_generate) {
                if (!model_->forward_token(next, pos, logits_.data(), &sub)) {
                    if (error) *error = "decode 前向失败: " + sub;
                    return false;
                }
                ++pos;
                ++stats_.main_forwards;
            }
        }

        // ---- 5. 统计：以「主模型实际产出」为真值 ----
        //
        // checked_a = 路径 A 里被采样检验过的草稿位置数（<= take）；
        // 路径 B 已经在上面自己加过 1。
        stats_.draft_accepted += accepted;
        stats_.draft_verified += checked_a;   // 路径 A 实际检验过的位置数

        if (verified) {
            // argmax[j] == draft[j+1] 才算草稿第 j+1 个 token 命中
            int32_t argmax_hit = 0;
            for (size_t j = 0; j + 1 < draft.size(); ++j) {
                if (j < vargmax.size() && vargmax[j] == draft[j + 1]) {
                    ++argmax_hit;
                }
            }
            stats_.verifier_argmax_hits += argmax_hit;
        }
    }

    // 事后统计：主模型相对「普通逐 token 解码」节省的前向次数
    //   普通解码 = prompt.size() + n_generate - 1 次前向
    //   （最后一个 token 不需要再前向）
    stats_.baseline_forwards =
        static_cast<int64_t>(prompt.size()) + n_generate -
        (n_generate > 0 ? 1 : 0);
    stats_.forwards_saved = stats_.baseline_forwards - stats_.main_forwards;

    // 不变式：提出 = 被检验 + 未被检验（预算裁剪 / 验证器不可用）
    stats_.draft_unchecked =
        (stats_.draft_proposed > stats_.draft_verified)
            ? stats_.draft_proposed - stats_.draft_verified
            : 0;

    return true;
}

int32_t SpecGenerator::sample_next(const std::vector<int32_t>& hist,
                                   const SampleConfig& cfg, Rng* rng,
                                   int32_t vocab, int32_t n_recent_max,
                                   std::vector<int32_t>* recent) {
    // 与 Transformer::generate 行 361-382 逐句对应
    recent->clear();
    const int32_t total = static_cast<int32_t>(hist.size());
    const int32_t from = std::max(0, total - n_recent_max);
    for (int32_t i = from; i < total; ++i) {
        recent->push_back(hist[static_cast<size_t>(i)]);
    }
    const int32_t next =
        sample(logits_.data(), vocab, cfg, *rng,
               recent->empty() ? nullptr : recent->data(),
               static_cast<int32_t>(recent->size()));
    if (next < 0 || next >= vocab) return -1;
    return next;
}

std::string SpecGenerator::describe() const {
    std::ostringstream os;
    os << stats_.describe();
    os << "；验证器创建 " << verifier_builds_ << " 次";
    return os.str();
}

}  // namespace dsv41
