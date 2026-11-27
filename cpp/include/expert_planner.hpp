// expert_planner.hpp -- 专家存储分层规划器
//
// 目标：给定显存容量和专家热度，决定「哪些专家放显存、哪些放内存」。
//
// 设计依据（实测数据）：
//   单专家 IQ1_S = 6.59 MiB（gate/up/down 各 2.20 MiB）
//   每 token 需 40 层 x top-6 = 240 次专家前向
//
//   各档成本（实测）：
//     显存常驻命中      1.16 ms/专家
//     mmap 冷缺页       14.45 ms/专家（首次）
//     mmap 热           1.55 ms/专家
//     RAM 预热后 H2D    3.02 ms/专家（6.59 MiB / 2.13 GB/s）
//     显存未命中(H2D)   4.00 ms/专家（含缺页）
//
// 决策模型：
//   显存槽位有限，应放「未来命中概率最高」的专家。
//   一个专家进入显存的价值 =
//       P(再次命中) x (未命中成本 - 命中成本)
//       = P x (4.00 - 1.16) = P x 2.84 ms
//
//   而它占用 1 个槽位，挤掉的是「当前槽位里最冷的那个」。
//   所以：新专家热度 > 被挤者热度 x 阈值 时才换。
//
// 内存（RAM）层：
//   RAM 有 274 GB，模型 217 GiB，能完全装下。
//   但 mmap 不会主动预热，访问仍是缺页。
//   策略：把「显存装不下的所有专家」按需读进 RAM（而非每次从磁盘缺页）。
//   实现上等价于「全量预热」——但那样要 4 分钟启动时间。
//
//   折中：只预热「热度排名前 N%」的专家到 RAM。
//   N 由「显存容量 + 预计运行 token 数」决定。
//
// 本文件只做规划，不做实际搬运。规划结果交给 ResidentPool / ExpertStream。
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "expert_heat.hpp"

namespace dsv41 {

/// 一个专家在规划里的归属
enum class ExpertHome : uint8_t {
    Vram = 0,   ///< 进显存常驻（最高价值）
    Ram = 1,    ///< 进内存缓存（次高价值，避免缺页）
    Disk = 2,   ///< 留在 mmap/磁盘（低价值，按需读）
};

struct ExpertPlacement {
    int32_t layer = -1;
    int32_t expert = -1;
    uint32_t heat = 0;        ///< 热度（观测次数）
    ExpertHome home = ExpertHome::Disk;
};

struct PlannerConfig {
    /// 显存可用字节（给专家的部分）
    int64_t vram_bytes = 0;
    /// 内存可用字节（给专家预热的）
    int64_t ram_bytes = 0;
    /// 单专家字节（IQ1_S = 6.59 MiB；不同层可能不同，用最大值保守估计）
    int64_t expert_bytes = 6912000;   // 实测 6,912,000
    /// 显存逐出阈值：新专家热度要达到被逐者的多少倍才换
    float vram_swap_ratio = 2.0f;
};

struct PlannerStats {
    int32_t n_vram = 0;
    int32_t n_ram = 0;
    int32_t n_disk = 0;
    int64_t vram_used = 0;
    int64_t ram_used = 0;
    /// 预计命中率（按热度加权）
    double expected_hit_rate = 0.0;
};

/// 按热度把 (layer, expert) 分配到三档存储。
///
/// 输入 heat 需要已经 observe 过足够样本（warmed_up()）。
/// 输出按 layer 分组，便于调用方逐层装填。
class ExpertPlanner {
public:
    /// 规划一次。返回统计。
    PlannerStats plan(const ExpertHeat& heat, const PlannerConfig& cfg,
                      int32_t n_layers, int32_t n_experts);

    /// 取某层的规划结果
    [[nodiscard]] const std::vector<ExpertPlacement>& layer(int32_t l) const {
        static const std::vector<ExpertPlacement> kEmpty;
        if (l < 0 || l >= static_cast<int32_t>(by_layer_.size())) return kEmpty;
        return by_layer_[static_cast<size_t>(l)];
    }

    [[nodiscard]] const PlannerStats& stats() const noexcept { return stats_; }

    [[nodiscard]] std::string describe() const;

private:
    std::vector<std::vector<ExpertPlacement>> by_layer_;
    PlannerStats stats_;
};

}  // namespace dsv41
