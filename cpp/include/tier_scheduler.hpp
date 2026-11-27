// ============================================================================
// tier_scheduler.hpp —— 六层存储的搬运调度
//
// 这是整个项目最初的目标：按 token 把专家从低层搬到高层，隐藏延迟。
//
// 前提（已由前面的模块提供）：
//   放置方案   — placement.hpp 决定哪些专家驻留哪层
//   专家切片   — expert_slice.hpp 能从 mmap 定位任意 (layer, expert)
//   投机预取   — spec_prefetch.hpp 给出下一 token 的候选
//   链路带宽   — net/bandwidth.py 实测的 gen x width
//
// 调度器要解决的问题：
//   每个 token 需要 6 个路由专家 + 1 个共享专家。
//   它们可能分布在 L1(显存/内存) / L2 / L3(傲腾) / L4(SSD缓存) / L5(GGUF)
//   / L6(网络)。调度器必须在 GPU 算当前 token 的同时，把下一批数据搬上来。
//
// 关键约束（用户明确要求）：
//   1. 专家整体搬运，绝不跨 unit 拆分
//   2. 预取不能饿死当前 token 的必需搬运 —— 必须留带宽预算
//   3. 链路不对称（本机 Gen1 x8 x2 = 4 GB/s）时，按 unit 实际带宽分配
//
// 设计要点：
//   - 用双缓冲（ping-pong）：当前 token 用 buf[cur]，预取写 buf[nxt]
//   - 每次搬运是一个 CopyTask，带 src/dst 层级与字节数
//   - 时间估算用「串行累加 per-link 耗时」，因为同一条 PCIe 上的搬运无法并行
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "placement.hpp"
#include "spec_prefetch.hpp"
#include "tier_model.hpp"

namespace dsv41 {

/// 一次搬运任务
struct CopyTask {
    int32_t layer = 0;
    int32_t expert = 0;
    Tier    from = Tier::L5_Gguf;
    Tier    to = Tier::L1_Hot;

    /// 目标 unit（to == L1_Hot 时有效）
    int32_t to_unit = -1;

    int64_t bytes = 0;

    /// 是否由投机预取产生
    bool speculative = false;

    /// 预估耗时（秒），由估算器填写
    double est_seconds = 0.0;
};

/// 一个 token 的调度计划
struct TokenPlan {
    /// 必须在本 token 计算前完成的搬运（按依赖顺序）
    std::vector<CopyTask> critical;

    /// 可在计算间隙执行的预取
    std::vector<CopyTask> prefetch;

    int64_t critical_bytes = 0;
    int64_t prefetch_bytes = 0;

    /// 预估：临界路径耗时 / 预取耗时
    double critical_seconds = 0.0;
    double prefetch_seconds = 0.0;

    /// 该 token 的预估总延迟（临界 + 未被隐藏部分）
    double total_seconds = 0.0;

    /// 是否发生带宽挤压（预取被裁剪）
    bool prefetch_throttled = false;
};

/// 链路带宽表。
///
/// 单位字节/秒。key 是 (from, to) 的有序对，用 3 位层号编码：
///   key = from * 8 + to
///
/// 未给出的组合按 0 处理（不可能发生的搬运）。
struct LinkBandwidth {
    /// 每条链路的实测带宽
    int64_t bw[8][8] = {};

    void set(Tier from, Tier to, int64_t bytes_per_sec) {
        bw[static_cast<int>(from)][static_cast<int>(to)] = bytes_per_sec;
    }
    [[nodiscard]] int64_t get(Tier from, Tier to) const {
        return bw[static_cast<int>(from)][static_cast<int>(to)];
    }
};

/// 从 StorageConfig 构造链路表，并把实测的 unit 带宽填进去。
///
/// 规则：
///   任意层 → L1 的 GPU unit：走该 GPU 的 link_bandwidth
///   任意层 → L1 的 CPU unit：走该 NUMA 的内存带宽
///   L2 ↔ L3/L4/L5：按介质标称（实际由探测填入）
LinkBandwidth build_link_table(const StorageConfig& storage);

/// 调度器
class TierScheduler {
public:
    /// n_experts 是每层路由专家数（V4.1 为 384），用于把 (layer, expert)
    /// 映射到 PlacementPlan.slots 的索引。
    TierScheduler(const StorageConfig& storage, LinkBandwidth links,
                  int32_t n_experts = 384);

    /// 为一个 token 生成搬运计划。
    ///
    /// routed:      6 个路由专家编号
    /// placed:      放置方案（决定每个专家当前在哪层）
    /// layout:      专家布局（决定单个专家字节数）
    /// expert_bytes_of: 取 (layer, expert) 的字节数
    /// speculative: 预取候选（可为空）
    /// step_seconds: 本 token 的预估计算耗时，用于判断预取能塞多少
    ///
    /// 输出经过带宽约束裁剪：预取只占用 budget_ratio 的链路容量。
    TokenPlan plan_token(int32_t layer,
                         const int32_t* routed, int32_t n_routed,
                         const PlacementPlan& placed,
                         const LinkBandwidth& links,
                         const std::vector<PrefetchCandidate>& speculative,
                         double step_seconds,
                         float prefetch_budget_ratio = 0.6f);

    /// 累计统计
    struct Stats {
        int64_t tokens = 0;
        int64_t critical_bytes = 0;
        int64_t prefetch_bytes = 0;
        int64_t prefetch_hits = 0;
        int64_t prefetch_issued = 0;
        int64_t throttled_tokens = 0;
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    [[nodiscard]] std::string describe() const;

private:
    /// 估算一批任务在给定链路上串行执行的耗时
    static double estimate_seconds(const std::vector<CopyTask>& tasks,
                                   const LinkBandwidth& links);

    StorageConfig storage_;
    LinkBandwidth links_;
    int32_t n_experts_ = 384;
    Stats stats_;
};

}  // namespace dsv41
