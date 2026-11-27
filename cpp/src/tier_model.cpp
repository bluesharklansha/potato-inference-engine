// ============================================================================
// tier_model.cpp —— 配置校验与 KV 预设
// ============================================================================
#include "tier_model.hpp"

namespace dsv41 {

std::vector<std::string> StorageConfig::validate() const {
    std::vector<std::string> problems;

    if (units.empty()) {
        problems.emplace_back("没有任何 L1 unit 被配置");
    }

    // L1 中 GPU 单元与 NUMA 单元的带宽应有实测值
    for (const auto& u : units) {
        if (u.bandwidth_bytes_per_sec <= 0) {
            problems.emplace_back(
                "unit " + std::to_string(u.id) +
                " 未探测到带宽；PRIORITY 策略需要实测值");
        }
    }

    if (split_policy == SplitPolicy::Priority) {
        // 全部带宽相同则优先级退化为均分，这是合法的，但值得提示
        bool all_equal = true;
        for (size_t i = 1; i < units.size(); ++i) {
            if (units[i].bandwidth_bytes_per_sec !=
                units[0].bandwidth_bytes_per_sec) {
                all_equal = false;
                break;
            }
        }
        if (all_equal && units.size() > 1) {
            problems.emplace_back(
                "各 unit 带宽相同，PRIORITY 将与 UNIFORM 等价（不是错误，仅供参考）");
        }
    }

    // 用户洞察：L5 若已在固态上，L4 固态缓存无收益
    if (ssd_cache.enabled()) {
        // 这里无法从配置直接得知 L5 介质，由调用方通过 gguf_media 语义约定：
        // 若 ram_budget_bytes>0 且 ssd_cache 容量 > 0 而 L3 关闭，仅提示。
        problems.emplace_back(
            "L4 已启用：若 L5 本身在 NVMe/SSD 上，L4 与 L5 同介质，命中无收益");
    }

    if (optane.enabled() && optane.media != MediaKind::Optane) {
        problems.emplace_back("L3 介质必须是 Optane，否则请改用 L4");
    }

    if (network.enabled && network.base_url.empty()) {
        problems.emplace_back("L6 已启用但未给 base_url");
    }

    if (pin_expert_to_numa && numa_nodes > 1) {
        // 这是正确配置，但若 L1 单元数少于 NUMA 数，会有节点没有热层
        if (static_cast<int32_t>(units.size()) < numa_nodes) {
            problems.emplace_back(
                "L1 unit 数少于 NUMA 节点数；部分节点只能走 L2 内存");
        }
    }

    if (kv_policy.segments.empty()) {
        problems.emplace_back("KV 策略没有分段");
    }

    return problems;
}

std::vector<HybridKvPolicy> builtin_kv_presets() {
    return {
        // 全上下文统一精度
        {"uniform-f16", {{1.00, 16, 16}}},
        {"uniform-q8",  {{1.00, 8, 8}}},

        // K 比 V 精度高：K 参与注意力打分，误差影响更大
        {"k-heavy",     {{1.00, 8, 4}}},

        // 近端全精度、远端降精度：长上下文省显存的主力手段
        {"sliding", {
            {0.25, 16, 16},
            {0.50, 8, 8},
            {0.75, 8, 4},
            {1.00, 4, 4},
        }},

        // 激进：只在最近 1/8 上下文保留全精度
        {"aggressive", {
            {0.125, 16, 16},
            {0.375, 8, 8},
            {1.000, 4, 3},
        }},
    };
}

}  // namespace dsv41
