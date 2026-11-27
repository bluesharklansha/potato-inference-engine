// ============================================================================
// placement.hpp —— 专家放置
//
// 核心原则（用户多次强调）：
//   **专家跨卡/跨 unit 切分，不是层切分。**
//   按层切 = 卡间串联（第 N 层等第 N-1 层）；按专家切 = 卡间并联。
//   且并联天然容忍卡间带宽差异，这正是本机 8 GB/s vs 2 GB/s 所需要的。
//
// 硬约束：一个专家整体落在一个 unit 内，绝不拆分。
//
// 尺寸模型：由 ExpertLayout 提供。
//   定长格式（UD-IQ1_S / Q2_K）走「一次除法」的快速路径；
//   变长格式（UD-IQ3_XXS）走装箱。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "expert_layout.hpp"
#include "tier_model.hpp"

namespace dsv41 {

/// 一个专家槽位的归宿
struct ExpertSlot {
    int32_t layer = 0;
    int32_t expert = 0;
    Tier    tier = Tier::L5_Gguf;
    int32_t unit = -1;    // tier==L1_Hot 时有效
    int64_t bytes = 0;    // 该专家实际占的字节（变长布局下逐槽不同）
};

struct PlacementPlan {
    std::vector<ExpertSlot> slots;

    std::vector<int32_t> per_unit_slots;
    std::vector<int64_t> per_unit_bytes;
    std::vector<double>  unit_fill_ratio;   // 占该 unit 可用容量

    int64_t bytes_in_tier[7] = {};   // 索引按 Tier 值 1..6
    int32_t slots_in_tier[7] = {};

    // 该次规划用的是定长还是变长路径，便于日志与回归对比
    bool uniform_layout = true;

    [[nodiscard]] std::string summary() const;
};

/// 按 "填满 L1 四整体 → L2 → L3 → L4 → L5" 顺序放置。
///
/// PRIORITY 策略：显存单元先全额填满，剩余按 effective_score 在 CPU 单元间加权。
/// UNIFORM 策略：各单元直接按物理容量填。
///
/// 布局一旦变长，容量判定从除法改为累加，且槽位字节逐个记录。
PlacementPlan plan_placement(const ModelConfig& cfg,
                             const StorageConfig& storage,
                             const QuantFormat& fmt);

/// 直接接受布局对象的版本，便于测试注入与复用。
PlacementPlan plan_placement(const ModelConfig& cfg,
                             const StorageConfig& storage,
                             const ExpertLayout& layout,
                             bool uniform_layout);

}  // namespace dsv41
