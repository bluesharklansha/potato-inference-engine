// ============================================================================
// sharded_moe.hpp —— 六层调度驱动的 MoE 前向
//
// 这是把 placement / tier_scheduler / ExpertStream 三者装配起来的那一层。
//
// 为什么需要单独一层：
//   现有 moe_forward_token 是「直接读 mmap 算」，能跑通但没有楼层概念。
//   这个类在它外面套一层「先问调度器要计划，再按计划搬运，最后算」。
//   保持 moe_forward_token 不变，这样：
//     - 不接入调度时行为完全不变（已实测的 6.17 秒路径不受影响）
//     - 接入后可以逐步替换内部实现
//
// 数据流（每个 token、每层）：
//
//   1. 路由得到 6 个专家编号（复用 moe_forward_token 的 gate + noaux_tc）
//   2. 问 TierScheduler：这 6 个专家现在在哪层？要搬多少字节？
//      - 已在 L1（显存常驻）→ 无需搬运
//      - 在 L5（GGUF）→ 搬到 L1 的目标 unit
//   3. 按 to_unit 分发搬运：ExpertStream 负责实际 H2D
//   4. 算完释放（或留在显存做热缓存）
//
// 与原需求的对应：
//   - 「专家整体搬运，不跨 unit 拆分」→ CopyTask 的粒度就是单个专家
//   - 「拆专家到不同卡而不是拆层」→ to_unit 按经验证过的 placement 分配
//   - 「单个专家不跨 NUMA」→ 同上
//   - 「每卡可设保留显存量」→ StorageConfig 的 unit 容量已扣除 reserved
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "expert_layout.hpp"
#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "moe_forward.hpp"
#include "placement.hpp"
#include "spec_prefetch.hpp"
#include "tier_model.hpp"
#include "tier_scheduler.hpp"

namespace dsv41 {

/// 调度统计
struct ShardStats {
    int64_t tokens = 0;
    int64_t layers = 0;

    /// 命中 L1（常驻显存，无需搬运）
    int64_t hits_l1 = 0;
    /// 需要从 L5/磁盘搬上来的
    int64_t misses = 0;
    /// 搬运的字节总数
    int64_t bytes_moved = 0;

    /// 每个 unit 被分到的专家次数（验证「拆专家到不同卡」是否生效）
    std::vector<int64_t> per_unit_assignments;

    /// 调度器给的预估耗时累计
    double est_critical_seconds = 0.0;
    double est_prefetch_seconds = 0.0;

    [[nodiscard]] double l1_hit_rate() const noexcept {
        const int64_t t = hits_l1 + misses;
        return t ? static_cast<double>(hits_l1) / static_cast<double>(t) : 0.0;
    }
};

/// 六层调度驱动的 MoE
class ShardedMoE {
public:
    ShardedMoE() = default;

    /// 初始化。
    ///
    /// cfg:      模型配置（决定专家数与尺寸）
    /// storage:  六层存储配置（单元容量、带宽）
    /// fmt:      量化格式
    ///
    /// 会生成 PlacementPlan 并建好 TierScheduler。
    /// 失败时（例如没有配置任何 L1 单元）不报错，只是退化为「全部从头搬」。
    bool init(const ModelConfig& cfg, const StorageConfig& storage,
              const QuantFormat& fmt, int32_t n_experts = 384,
              std::string* error = nullptr);

    [[nodiscard]] bool ready() const noexcept { return initialized_; }

    /// 该专家当前驻留在哪一层（由 PlacementPlan 决定）
    [[nodiscard]] Tier tier_of(int32_t layer, int32_t expert) const;

    /// 该专家应该被搬到哪个 unit（-1 表示无处可放，只能 CPU）
    [[nodiscard]] int32_t unit_of(int32_t layer, int32_t expert) const;

    /// 为一个 token 的一层算搬运计划。
    ///
    /// routed: 路由出的专家编号
    /// 返回的计划里 critical 就是本 token 必须搬的。
    TokenPlan plan(int32_t layer, const int32_t* routed, int32_t n_routed,
                   double step_seconds,
                   const std::vector<PrefetchCandidate>& spec = {});

    /// 记录一次实际搬运（供统计与后续优化参考）
    void note_move(int32_t to_unit, int64_t bytes, bool was_hit);

    [[nodiscard]] const ShardStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const PlacementPlan& placement() const noexcept {
        return plan_;
    }
    [[nodiscard]] std::string describe() const;

    /// 该专家单槽字节数（变长布局下逐槽不同，取 placement 里的值）
    [[nodiscard]] int64_t expert_bytes(int32_t layer, int32_t expert) const;

private:
    bool initialized_ = false;
    int32_t n_experts_ = 384;

    StorageConfig storage_;
    PlacementPlan plan_;

    /// 把 (layer, expert) 映射到 slots 下标。空表示未建立索引。
    std::vector<int32_t> slot_index_;   // [layer*n_experts + expert]
    int32_t n_layers_indexed_ = 0;

    std::unique_ptr<TierScheduler> sched_;
    ShardStats stats_;
};

}  // namespace dsv41
