// ============================================================================
// moe_union.cpp —— 专家并集调度表的构造
// ============================================================================
#include "moe_union.hpp"

#include <algorithm>
#include <unordered_map>

namespace dsv41 {

UnionPlan build_union_plan(const int32_t* picks, const float* weights,
                           int32_t n_tok, int32_t k, int32_t n_experts,
                           int32_t* dropped) {
    UnionPlan plan;
    if (dropped != nullptr) *dropped = 0;
    if (picks == nullptr || weights == nullptr || n_tok <= 0 || k <= 0 ||
        n_experts <= 0) {
        return plan;
    }

    // expert -> 在 plan.tasks 里的下标（构完再排序，这里先用 map 归并）
    std::unordered_map<int32_t, int32_t> pos;
    pos.reserve(static_cast<size_t>(n_experts));

    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t j = 0; j < k; ++j) {
            const int32_t idx = t * k + j;
            const int32_t e = picks[idx];
            if (e < 0 || e >= n_experts) {
                if (dropped != nullptr) ++(*dropped);
                continue;
            }
            auto it = pos.find(e);
            if (it == pos.end()) {
                UnionTask task;
                task.expert = e;
                task.tokens.push_back(t);
                task.weights.push_back(weights[idx]);
                pos.emplace(e, static_cast<int32_t>(plan.tasks.size()));
                plan.tasks.push_back(std::move(task));
            } else {
                UnionTask& task = plan.tasks[static_cast<size_t>(it->second)];
                task.tokens.push_back(t);
                task.weights.push_back(weights[idx]);
            }
        }
    }

    // 按 expert 升序（顺序访存更友好，也便于和别处对拍）
    std::sort(plan.tasks.begin(), plan.tasks.end(),
              [](const UnionTask& a, const UnionTask& b) {
                  return a.expert < b.expert;
              });
    // 每个任务内按 token 升序（稳定，便于复现）
    for (auto& task : plan.tasks) {
        const int32_t n = task.n_tokens();
        if (n <= 1) continue;
        std::vector<int32_t> order(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return task.tokens[static_cast<size_t>(a)] <
                   task.tokens[static_cast<size_t>(b)];
        });
        std::vector<int32_t> tk(static_cast<size_t>(n));
        std::vector<float> wt(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            tk[static_cast<size_t>(i)] = task.tokens[static_cast<size_t>(order[static_cast<size_t>(i)])];
            wt[static_cast<size_t>(i)] = task.weights[static_cast<size_t>(order[static_cast<size_t>(i)])];
        }
        task.tokens.swap(tk);
        task.weights.swap(wt);
    }
    return plan;
}

double union_traffic_ratio(const UnionPlan& plan, int32_t n_tok) {
    if (n_tok <= 0) return 1.0;
    const int32_t picks = plan.n_picks();
    if (picks <= 0) return 1.0;
    // 逐 token 方案要搬 picks 份专家权重；并集方案只搬 n_tasks 份
    return static_cast<double>(plan.n_tasks()) / static_cast<double>(picks);
}

}  // namespace dsv41
