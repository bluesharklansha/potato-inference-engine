// ============================================================================
// spec_decode.hpp —— 投机解码框架
//
// 先说清楚一件事（避免误解）：
//
//   官方 model.py 提到的 DSpark 是**独立的 draft head**（`forward_spec`），
//   但在 UD-IQ1_S 这个 GGUF 里**没有任何 DSpark 张量**（实测层 37-39
//   只有普通 MoE，无 draft 权重）。参考实现自己也写明：
//     "Only the forward pass is implemented here -- nothing calls forward_spec,
//      so these are read but the speculative-decoding loop itself is out of scope."
//
//   所以本文件实现的是**不依赖 draft 权重**的投机解码：
//   用主模型自身做 draft（self-speculative），也就是：
//     1. 用「廉价近似」猜 k 个 token
//     2. 用完整前向并行验证这 k 个
//     3. 接受最长匹配的前缀，拒绝处补一个正确 token
//
//   这在实践中有意义：验证 k 个 token 的成本 ≈ 验证 1 个（因为权重读取
//   占主导），所以只要接受率 > 1/k 就有净收益。
//
// 本实现提供两种 draft 策略：
//
//   a) NgramDraft —— 用已生成文本里的 n-gram 匹配来猜（无需额外计算）
//   b) GreedyDraft —— 用温度 0 的 top-1 连续猜（需要 k 次廉价探索）
//
// 验证阶段用**精确的温度采样检查**（标准 speculative sampling）：
//   对每个位置 i，接受概率 = min(1, p_target(x_i) / p_draft(x_i))
//   拒绝时从归一化的 max(0, p_target - p_draft) 重采样。
//
// 本实现为了简单，采用**贪心验证**（temperature=0 时无损且高效）：
//   只接受与 argmax 一致的 draft token，遇到分歧立即停止。
//   这对 greedy 解码是**完全无损**的。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sampling.hpp"

namespace dsv41 {

/// draft 策略
enum class DraftMode : uint8_t {
    Ngram = 0,    // 用历史 n-gram 匹配
    Greedy = 1,   // 用连续 top-1 猜（当前实现退化为不猜，见下）
    None = 2,     // 关闭投机
};

/// 投机参数
struct SpecConfig {
    DraftMode mode = DraftMode::Ngram;
    /// 每次猜多少个 token
    int32_t n_draft = 4;
    /// n-gram 匹配用的阶数（Ngram 模式）
    int32_t ngram_order = 3;
    /// 是否用贪心验证（true = 只接受 argmax 一致的前缀，无损）
    bool greedy_verify = true;
};

/// 投机统计
struct SpecStats {
    int64_t draft_proposed = 0;    // 一共猜了多少 token
    int64_t draft_accepted = 0;    // 被接受了多少
    int64_t verify_calls = 0;      // 验证了几轮
    int64_t fallback_calls = 0;    // 无法猜测、退回普通解码的次数

    [[nodiscard]] double acceptance_rate() const noexcept {
        return draft_proposed ? static_cast<double>(draft_accepted) /
                                    static_cast<double>(draft_proposed)
                              : 0.0;
    }
    [[nodiscard]] std::string describe() const;
};

/// n-gram 草稿器
///
/// 维护已生成序列，用最后 (order-1) 个 token 去找历史里相同的上下文，
/// 把紧接着的 token 序列作为猜测。
class NgramDrafter {
public:
    void configure(int32_t order, int32_t n_draft);

    /// 记录一个已确认的 token
    void push(int32_t token);

    /// 清空
    void reset();

    /// 给出最多 n_draft 个猜测。返回实际猜的个数。
    int32_t propose(std::vector<int32_t>* out) const;

    [[nodiscard]] size_t size() const noexcept { return seq_.size(); }

private:
    int32_t order_ = 3;
    int32_t n_draft_ = 4;
    std::vector<int32_t> seq_;
};

/// 一次验证的结果
struct VerifyResult {
    /// 接受的 draft token 数（0 表示第一个就错了）
    int32_t accepted = 0;
    /// 拒绝位置的正确 token（若 accepted < proposed，这里有效）
    int32_t correction = -1;
    /// 是否还有更多 token 要生成
    bool ok = false;
};

/// 贪心验证的纯逻辑部分（与模型解耦，便于单测）。
///
/// draft:     猜的 token 序列
/// target_argmax: 对每个位置，模型给出的 argmax（长度 = draft.size()+1，
///                最后一个是「如果全接受，下一个该是什么」）
///
/// 返回接受数量与纠正 token。
VerifyResult verify_greedy(const std::vector<int32_t>& draft,
                           const std::vector<int32_t>& target_argmax);

/// 概率验证（标准 speculative sampling，用于 temperature > 0）。
///
/// target_probs: 对每个 draft 位置，模型在该位置对 draft token 的概率
/// draft_probs:  草稿模型给出的同一 token 的概率
/// 返回是否接受该位置。
bool accept_probabilistic(float target_p, float draft_p, float u);

}  // namespace dsv41
