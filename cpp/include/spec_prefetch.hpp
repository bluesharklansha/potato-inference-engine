// ============================================================================
// spec_prefetch.hpp —— 投机专家预取
//
// 用户提出的优化：专家不是按知识划分，而是按 token 类型划分。
// 那么 t-1 步的专家集合，很大程度上能预测 t 步的专家集合。
// 在 t-1 步**正在计算**（GPU 忙、PCIe 闲）的间隙，把 t 步可能用到的专家
// 提前搬进快层，就能把 PCIe 延迟藏掉。
//
// 关键约束（模型保证）：预取会与当前 token 的搬运争抢同一条 PCIe 链路。
// 本机 GPU1 只有 2 GB/s，预取错了就是纯亏损。因此设计三条纪律：
//
//   1. 置信度门限：转移概率低于阈值的候选不预取
//   2. 带宽预算：预取最多占用链路的一定比例，留足给当前 token
//   3. 自适应：按实际命中率反馈调整门限，错了就收敛回去
//
// 用户说"尽量预取，速度怎么快怎么来"——所以默认预算给得激进（0.6），
// 但保留反馈机制，宁可让它自己降下来，也不要写死。
// ============================================================================
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dsv41 {

/// 一个预取候选
struct PrefetchCandidate {
    int32_t layer = 0;
    int32_t expert = 0;
    float   confidence = 0.0f;   // 转移概率估计
    int64_t bytes = 0;
};

/// 转移统计：记录"选了专家 A 之后，下一 token 选专家 B"的次数。
///
/// 全量矩阵是 384x384x40 层，太大且绝大多数为 0，用稀疏表。
struct TransitionTable {
    /// layer -> (prev_expert -> 后继频次表)
    std::unordered_map<int32_t,
        std::unordered_map<int32_t,
            std::unordered_map<int32_t, uint32_t>>> table;

    /// prev -> 总观测次数，用于算条件概率
    std::unordered_map<int32_t,
        std::unordered_map<int32_t, uint32_t>> row_total;

    /// 记录一次观测：prev 集合 → next 集合 的所有配对。
    ///
    /// 用 span 语义（指针+长度）而不是 vector，避免在热路径上
    /// 构造临时 vector（每 token 每层都会调用）。
    void observe(int32_t layer,
                 const int32_t* prev, size_t n_prev,
                 const int32_t* next, size_t n_next) {
        auto& tbl = table[layer];
        auto& row = row_total[layer];
        for (size_t i = 0; i < n_prev; ++i) {
            const int32_t p = prev[i];
            auto& inner = tbl[p];
            for (size_t j = 0; j < n_next; ++j) {
                inner[next[j]] += 1;
            }
            row[p] += static_cast<uint32_t>(n_next);
        }
    }

    /// 便利重载：从 vector 观测
    void observe(int32_t layer,
                 const std::vector<int32_t>& prev_experts,
                 const std::vector<int32_t>& next_experts) {
        observe(layer,
                prev_experts.data(), prev_experts.size(),
                next_experts.data(), next_experts.size());
    }

    /// P(next=expert | prev) 的估计。无观测时返回 0。
    [[nodiscard]] float prob(int32_t layer, int32_t prev, int32_t next) const {
        auto lt = table.find(layer);
        if (lt == table.end()) return 0.0f;
        auto pt = lt->second.find(prev);
        if (pt == lt->second.end()) return 0.0f;
        auto nt = pt->second.find(next);
        if (nt == pt->second.end()) return 0.0f;
        auto rt = row_total.find(layer);
        if (rt == row_total.end()) return 0.0f;
        auto rp = rt->second.find(prev);
        if (rp == rt->second.end() || rp->second == 0) return 0.0f;
        return static_cast<float>(nt->second) / static_cast<float>(rp->second);
    }
};

struct PrefetchConfig {
    /// 置信度门限：低于此值不预取。初始值偏激进，由反馈机制下调。
    float min_confidence = 0.15f;

    /// 预取可占用的链路带宽比例。留其余给当前 token 的必需搬运。
    float bandwidth_budget = 0.60f;

    /// 每层最多预取多少个专家（与 top-6 对齐，略多几个冗余）
    int32_t max_candidates_per_layer = 8;

    /// 单次预取的最大字节数，防止一条 token 把链路吃掉
    int64_t max_prefetch_bytes_per_step = 64LL << 20;

    /// 自适应：命中率低于此值时收紧门限
    float adaptive_low_hit_rate = 0.25f;
    /// 自适应：命中率高于此值时放宽门限
    float adaptive_high_hit_rate = 0.55f;

    /// 门限调整步长
    float confidence_step = 0.02f;
    float min_confidence_floor = 0.02f;
    float max_confidence_ceiling = 0.60f;
};

/// 预取统计，用于反馈与观测
struct PrefetchStats {
    int64_t issued = 0;
    int64_t hit = 0;
    int64_t bytes_fetched = 0;
    int64_t wasted_bytes = 0;

    [[nodiscard]] double lifetime_hit_rate() const {
        return issued ? static_cast<double>(hit) / static_cast<double>(issued) : 0.0;
    }
};

/// 投机预取器
class SpeculativePrefetcher {
public:
    explicit SpeculativePrefetcher(PrefetchConfig cfg = {}) : cfg_(cfg) {}

    /// 根据上一 token 的专家集合，生成下一 token 的预取候选。
    ///
    /// 调用时机：t-1 步**已提交计算**、GPU 正在算、PCIe 空闲的那一刻。
    /// 不要在上一步还没算完时调用——那时预取会和必需搬运抢带宽。
    [[nodiscard]] std::vector<PrefetchCandidate>
    plan(const TransitionTable& hist,
         int32_t layer,
         const std::vector<int32_t>& prev_experts,
         int64_t expert_bytes,
         int64_t available_bandwidth_bps,
         double step_seconds) const;

    /// 一个预取周期结束后回填实际命中情况，驱动门限自适应。
    void feedback(int64_t issued, int64_t hit, int64_t bytes, int64_t wasted);

    [[nodiscard]] const PrefetchStats& stats() const noexcept { return stats_; }
    [[nodiscard]] float confidence_threshold() const noexcept {
        return cfg_.min_confidence;
    }

    /// 最近一个窗口的命中率。自适应用这个，不用生命周期累计值——
    /// 否则早期的低命中会永久拖住门限，让它一路调到顶再也降不回来。
    [[nodiscard]] double window_hit_rate() const noexcept {
        return win_issued_ ? static_cast<double>(win_hit_) /
                             static_cast<double>(win_issued_)
                           : 0.0;
    }

private:
    PrefetchConfig cfg_;
    PrefetchStats  stats_;

    // 自适应用的滑动窗口
    int64_t win_issued_ = 0;
    int64_t win_hit_ = 0;
};

}  // namespace dsv41
