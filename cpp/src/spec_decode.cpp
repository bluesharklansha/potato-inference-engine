// ============================================================================
// spec_decode.cpp
// ============================================================================
#include "spec_decode.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace dsv41 {

std::string SpecStats::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);
    os << "投机统计: 猜 " << draft_proposed << " 个，接受 " << draft_accepted
       << " 个（接受率 " << (acceptance_rate() * 100.0) << "%），验证 "
       << verify_calls << " 轮，退回 " << fallback_calls << " 次";
    return os.str();
}

void NgramDrafter::configure(int32_t order, int32_t n_draft) {
    order_ = std::max(1, order);
    n_draft_ = std::max(1, n_draft);
}

void NgramDrafter::push(int32_t token) { seq_.push_back(token); }

void NgramDrafter::reset() { seq_.clear(); }

int32_t NgramDrafter::propose(std::vector<int32_t>* out) const {
    if (!out) return 0;
    out->clear();
    if (n_draft_ <= 0 || seq_.empty()) return 0;

    const int32_t ctx = order_ - 1;
    if (ctx <= 0) return 0;
    if (static_cast<int32_t>(seq_.size()) < ctx) return 0;

    // 当前上下文 = 最后 ctx 个 token
    const size_t cur = seq_.size() - static_cast<size_t>(ctx);

    // 从后往前找最近一次相同上下文（最近的更可能重复）
    for (size_t pos = seq_.size(); pos-- > 0;) {
        if (pos < static_cast<size_t>(ctx)) break;
        const size_t start = pos - static_cast<size_t>(ctx);

        bool same = true;
        for (int32_t i = 0; i < ctx; ++i) {
            if (seq_[start + static_cast<size_t>(i)] !=
                seq_[cur + static_cast<size_t>(i)]) {
                same = false;
                break;
            }
        }
        if (!same) continue;

        // 找到匹配：取 pos 之后最多 n_draft 个
        for (int32_t k = 0; k < n_draft_; ++k) {
            const size_t idx = pos + static_cast<size_t>(k);
            if (idx >= seq_.size()) break;
            out->push_back(seq_[idx]);
        }
        if (!out->empty()) return static_cast<int32_t>(out->size());
        // 匹配在序列末尾，没有后继可用，继续向前找
    }
    return 0;
}

VerifyResult verify_greedy(const std::vector<int32_t>& draft,
                           const std::vector<int32_t>& target_argmax) {
    VerifyResult r;
    if (target_argmax.empty()) {
        r.ok = false;
        return r;
    }

    // 逐个比对：draft[i] 必须等于模型在该位置的 argmax
    for (size_t i = 0; i < draft.size(); ++i) {
        if (i >= target_argmax.size()) break;
        if (draft[i] == target_argmax[i]) {
            ++r.accepted;
            continue;
        }
        // 分歧：纠正为模型的选择
        r.correction = target_argmax[i];
        r.ok = true;
        return r;
    }

    // 全接受：下一个 token 是最后一个 argmax
    r.ok = true;
    if (target_argmax.size() > draft.size()) {
        r.correction = target_argmax[draft.size()];
    } else {
        r.correction = -1;   // 没有更多信息
    }
    return r;
}

bool accept_probabilistic(float target_p, float draft_p, float u) {
    if (draft_p <= 0.0f) return true;      // 草稿没给概率，无条件接受
    if (target_p <= 0.0f) return false;
    const float ratio = target_p / draft_p;
    const float thresh = (ratio > 1.0f) ? 1.0f : ratio;
    return u < thresh;
}

}  // namespace dsv41
