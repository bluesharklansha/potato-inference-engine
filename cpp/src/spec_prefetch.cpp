// ============================================================================
// spec_prefetch.cpp —— 投机预取实现
// ============================================================================
#include "spec_prefetch.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace dsv41 {

std::vector<PrefetchCandidate> SpeculativePrefetcher::plan(
    const TransitionTable& hist,
    int32_t layer,
    const std::vector<int32_t>& prev_experts,
    int64_t expert_bytes,
    int64_t available_bandwidth_bps,
    double step_seconds) const {

    // ---- 预算：这一步能动多少字节 ----
    //
    // 三条约束取最小：
    //   1. 没有可用带宽 → 零预算。预取必须有链路才有意义，
    //      带宽未知时保守地不预取，否则会与必需搬运抢资源。
    //   2. 链路的比例预算（bandwidth_budget × 步长）
    //   3. 配置的硬上限
    if (available_bandwidth_bps <= 0 || step_seconds <= 0.0) return {};

    const double usable =
        static_cast<double>(available_bandwidth_bps) *
        static_cast<double>(cfg_.bandwidth_budget) * step_seconds;
    const int64_t budget =
        std::min<int64_t>(cfg_.max_prefetch_bytes_per_step,
                          static_cast<int64_t>(usable));

    if (budget <= 0 || expert_bytes <= 0) return {};

    // ---- 候选：对上一 token 的每个专家，取转移概率最高的后继 ----
    // 只遍历该 prev 在转移表里**实际观测到**的后继，不全扫 384。
    // 稀疏表的意义就在这里：多数 (prev,next) 对从未出现。
    std::unordered_map<int32_t, float> best;
    for (int32_t p : prev_experts) {
        const auto lt = hist.table.find(layer);
        if (lt == hist.table.end()) continue;
        const auto pt = lt->second.find(p);
        if (pt == lt->second.end()) continue;

        const auto rt = hist.row_total.find(layer);
        if (rt == hist.row_total.end()) continue;
        const auto rp = rt->second.find(p);
        if (rp == rt->second.end() || rp->second == 0) continue;

        const float denom = static_cast<float>(rp->second);
        for (const auto& [n, count] : pt->second) {
            const float q = static_cast<float>(count) / denom;
            if (q < cfg_.min_confidence) continue;
            auto it = best.find(n);
            if (it == best.end() || q > it->second) best[n] = q;
        }
    }

    std::vector<PrefetchCandidate> cands;
    cands.reserve(best.size());
    for (const auto& [expert, q] : best) {
        cands.push_back(PrefetchCandidate{layer, expert, q, expert_bytes});
    }

    // 置信度降序；同分时按专家编号，保证可复现
    std::sort(cands.begin(), cands.end(),
              [](const PrefetchCandidate& a, const PrefetchCandidate& b) {
                  if (a.confidence != b.confidence)
                      return a.confidence > b.confidence;
                  return a.expert < b.expert;
              });

    // ---- 截断到预算与数量上限 ----
    std::vector<PrefetchCandidate> out;
    int64_t used = 0;
    for (const auto& c : cands) {
        if (static_cast<int32_t>(out.size()) >= cfg_.max_candidates_per_layer) break;
        if (used + c.bytes > budget) break;
        out.push_back(c);
        used += c.bytes;
    }
    return out;
}

void SpeculativePrefetcher::feedback(int64_t issued, int64_t hit,
                                     int64_t bytes, int64_t wasted) {
    stats_.issued += issued;
    stats_.hit += hit;
    stats_.bytes_fetched += bytes;
    stats_.wasted_bytes += wasted;

    win_issued_ += issued;
    win_hit_ += hit;

    // ---- 自适应门限 ----
    // 用固定大小的滑动窗口，窗口满了才评估并清零。
    // 不用生命周期累计值：早期低命中会永久拖住门限，一路调到上限降不回来。
    constexpr int64_t kWindow = 512;
    if (win_issued_ < kWindow) return;

    const double hr = window_hit_rate();
    if (hr < cfg_.adaptive_low_hit_rate) {
        // 命中率低 → 预取在做无用功，收紧门限
        cfg_.min_confidence =
            std::min(cfg_.max_confidence_ceiling,
                     cfg_.min_confidence + cfg_.confidence_step);
    } else if (hr > cfg_.adaptive_high_hit_rate) {
        // 命中率高 → 还有余量，放宽门限多预取一些
        cfg_.min_confidence =
            std::max(cfg_.min_confidence_floor,
                     cfg_.min_confidence - cfg_.confidence_step);
    }

    win_issued_ = 0;
    win_hit_ = 0;
}

}  // namespace dsv41
