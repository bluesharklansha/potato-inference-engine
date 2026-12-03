// ============================================================================
// expert_cache.hpp —— 专家热缓存 + 投机预取 + 多卡分发
//
// 这个模块把用户提出的三件事装在一起，因为它们共享同一份状态：
//
//   #8 投机预取  —— 用 t-1 层的路由预测 t 层的路由，在 GPU 忙时提前搬
//   #9 双卡       —— 专家按 unit 分发到不同卡，带宽与算力都用上
//   #12 热缓存    —— 最近用过的专家留在显存，不重复搬
//
// 为什么必须共享状态：
//   预取的目标是「缓存里有什么」，缓存驱逐决定「预取还放不放得下」，
//   而多卡决定「往哪块卡的缓存里放」。拆开做会互相打架。
//
// 设计（按用户明确的约束）：
//
//   1. **不预容量、不预取错**：预取错了就是纯亏损（PCIe 只有 2 GB/s）。
//      所以带置信度门限 + 带宽预算 + 命中率反馈自适应。
//
//   2. **专家整体驻留**：一个专家要么完整在显存里，要么不在。
//      绝不把单个专家拆到两张卡 —— 用户明确要求。
//
//   3. **LRU 驱逐**：容量不够时淘汰最久未用的。
//      驱逐粒度是整个专家。
//
//   4. **多卡按专家分发**：同一层内不同专家可以去不同卡（并联），
//      而不是把层切开（串联）。这是用户最初的核心诉求。
//
// 与 ExpertStream 的分工：
//   本模块决定「谁该在哪、要不要搬」；
//   ExpertStream 执行「给定 (layer,expert) 做一次前向」。
//   本模块不直接调 CUDA kernel。
// ============================================================================
#pragma once

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "spec_prefetch.hpp"

namespace dsv41 {

/// 缓存的键：层 + 专家
struct ExpertKey {
    int32_t layer = -1;
    int32_t expert = -1;

    bool operator==(const ExpertKey& o) const noexcept {
        return layer == o.layer && expert == o.expert;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const noexcept {
        return (static_cast<size_t>(k.layer) << 20) ^
               static_cast<size_t>(k.expert);
    }
};

/// 一个被缓存的专家
struct CachedExpert {
    ExpertKey key;
    int32_t   unit = -1;        // 在哪个 unit（卡）
    int64_t   bytes = 0;
    uint64_t  last_used = 0;    // 单调递增的访问序号
};

/// 缓存配置
struct ExpertCacheConfig {
    /// 每个 unit 的显存预算（字节）。units 数 = 卡数。
    std::vector<int64_t> unit_capacity;

    /// 是否启用投机预取
    bool enable_prefetch = true;

    /// 预取预算比例（占链路）
    float prefetch_budget = 0.60f;

    /// 单专家字节数（用于容量估算）。变长布局下以实际值为准。
    int64_t expert_bytes = 0;

    /// 是否按 last_used 真正执行驱逐（false 时纯统计，不驱逐）
    bool enable_eviction = true;
};

/// 统计
struct ExpertCacheStats {
    int64_t lookups = 0;
    int64_t hits = 0;            // 在缓存里
    int64_t misses = 0;          // 需要搬
    int64_t evictions = 0;
    int64_t loaded_bytes = 0;
    int64_t prefetch_issued = 0;
    int64_t prefetch_hit = 0;
    /// 各 unit 实际承载的专家数（验证拆专家到不同卡）
    std::vector<int64_t> per_unit_load;

    [[nodiscard]] double hit_rate() const noexcept {
        return lookups ? static_cast<double>(hits) / static_cast<double>(lookups)
                       : 0.0;
    }
    [[nodiscard]] double prefetch_hit_rate() const noexcept {
        return prefetch_issued
                   ? static_cast<double>(prefetch_hit) /
                         static_cast<double>(prefetch_issued)
                   : 0.0;
    }
};

/// 专家热缓存 + 预取 + 多卡分发
class ExpertCache {
public:
    ExpertCache() = default;

    bool init(const ExpertCacheConfig& cfg, std::string* error = nullptr);
    void reset();
    [[nodiscard]] bool ready() const noexcept { return !cfg_.unit_capacity.empty(); }

    /// 查询某专家当前在哪个 unit。
    ///
    /// 命中时刷新 last_used 并返回 unit；未命中返回 -1。
    /// 这是热路径，必须 O(1)。
    [[nodiscard]] int32_t lookup(int32_t layer, int32_t expert);

    /// 把一个专家放入缓存（搬运完成后调用）。
    ///
    /// bytes: 该专家的实际字节数（变长布局下逐槽不同）
    /// 容量不足时按 LRU 驱逐，驱逐失败（单个专家大于单元容量）返回 -1。
    int32_t insert(int32_t layer, int32_t expert, int64_t bytes);

    /// 为下一层生成预取计划。
    ///
    /// prev_experts: 当前层（或上一 token）的路由结果
    /// step_seconds: 本步计算耗时，用于估算能塞多少预取
    /// 返回候选列表（已按置信度与带宽预算裁剪）。
    std::vector<PrefetchCandidate> plan_prefetch(
        int32_t next_layer, const std::vector<int32_t>& prev_experts,
        int64_t available_bandwidth_bps, double step_seconds);

    /// 记录本层的实际路由，供转移表学习。
    ///
    /// 这是预取能工作的前提：专家按 token 类型划分，
    /// 所以相邻层的路由集合有相关性。
    void observe_routing(int32_t layer, const std::vector<int32_t>& routed);

    /// 预取完成后回填：实际用到了几个。
    void note_prefetch_result(int64_t issued, int64_t hit, int64_t bytes);

    /// 选择某个专家应该放到哪个 unit。
    ///
    /// 规则：优先选剩余容量最多的 unit（负载均衡）。
    /// 这样同一层的 6 个专家会分散到多张卡，形成并联。
    [[nodiscard]] int32_t pick_unit(int64_t bytes) const;

    [[nodiscard]] const ExpertCacheStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const TransitionTable& transitions() const noexcept {
        return trans_;
    }
    [[nodiscard]] const PrefetchStats& prefetch_stats() const noexcept {
        return prefetcher_.stats();
    }

    [[nodiscard]] std::string describe() const;

private:
    void evict_lru(int32_t unit, int64_t need_bytes);

    ExpertCacheConfig cfg_;
    ExpertCacheStats stats_;

    /// 键 -> 缓存的专家
    std::unordered_map<ExpertKey, CachedExpert, ExpertKeyHash> map_;

    /// 每个 unit 的 LRU 链（front = 最久未用）
    std::vector<std::list<ExpertKey>> lru_;
    /// 每个 unit 已用字节
    std::vector<int64_t> used_bytes_;

    uint64_t tick_ = 0;

    TransitionTable trans_;
    SpeculativePrefetcher prefetcher_;

    /// 上一层的路由（兼容用）
    std::vector<int32_t> prev_routed_;
    int32_t prev_layer_ = -1;

    /// 同一层在**上一个 token** 里的路由。
    ///
    /// 预取的预测源：token t 的第 N 层路由 -> 预测 token t+1 的第 N 层。
    /// 比「同 token 上一层」相关性高得多，时机也来得及。
    std::unordered_map<int32_t, std::vector<int32_t>> last_token_routing_;
};

}  // namespace dsv41
