// ============================================================================
// expert_resident_refresh.hpp -- 热区动态刷新
//
// 问题：
//   warm_from_heat 只在启动时调用一次，之后热区就固定了。
//   但路由热度随 token 变化（任务切换、上下文变化），
//   固定的热区会逐渐失配，命中率下降。
//
// 方案：
//   每 N 个 token 检查一次热度排名，
//   把「现在很热但不在显存」的专家换进来，
//   优先驱逐「现在很冷但占着槽」的。
//
//   与「用过的专家不卸载」不冲突：
//   只有明确变冷的才驱逐，且只在热度差异显著时才动。
//
// 本文件必须 ASCII、无 BOM。
// ============================================================================
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

namespace dsv41 {

class ExpertHeat;
class ExpertResidentPool;

/// 热区刷新器
class ExpertResidentRefresher {
public:
    struct Config {
        /// 每隔多少个 token 刷新一次
        int32_t every_tokens = 8;

        /// 新专家要比旧专家热多少倍才值得换
        /// （避免频繁抖动，换来换去都是同一批）
        double swap_ratio = 2.0;

        /// 每次最多换多少个（限制单次开销）
        int32_t max_swaps = 32;

        /// 总槽位数（每个专家 3 槽）
        int32_t total_slots = 0;
    };

    /// fetch 回调：与 warm_from_heat 相同签名
    using Fetch = std::function<bool(int32_t, int32_t, int32_t,
                                     const void**, int64_t*)>;

    void init(const Config& cfg);
    [[nodiscard]] bool ready() const noexcept { return cfg_.total_slots > 0; }

    /// 每个 token 结束时调用。返回本次换入的专家数。
    int32_t on_token_end(ExpertResidentPool* pool, const ExpertHeat& heat,
                         const Fetch& fetch, std::string* error = nullptr);

    /// 强制刷新一次（不受 every_tokens 限制）
    int32_t refresh_now(ExpertResidentPool* pool, const ExpertHeat& heat,
                        const Fetch& fetch, std::string* error = nullptr);

    struct Stats {
        int64_t refresh_calls = 0;
        int64_t swapped_in = 0;
        int64_t swapped_out = 0;
        int32_t last_swaps = 0;
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::string describe() const;

private:
    /// 当前热区里有哪些 (layer, expert)
    void rebuild_resident_set(ExpertResidentPool* pool);

    Config cfg_;
    Stats stats_;
    int32_t tokens_since_refresh_ = 0;
    // (layer<<16 | expert) 编码，便于哈希
    std::unordered_set<int32_t> resident_;
};

}  // namespace dsv41
