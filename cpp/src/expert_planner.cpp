// expert_planner.cpp -- 专家分层规划器实现
#include "expert_planner.hpp"

#include <sstream>
#include <unordered_map>

namespace dsv41 {

PlannerStats ExpertPlanner::plan(const ExpertHeat& heat, const PlannerConfig& cfg,
                                 int32_t n_layers, int32_t n_experts) {
    stats_ = PlannerStats{};
    by_layer_.assign(static_cast<size_t>(std::max(0, n_layers)), {});

    if (n_layers <= 0 || n_experts <= 0 || cfg.expert_bytes <= 0) {
        return stats_;
    }

    // ---- 1. 收集所有「被观测过」的专家及其热度 ----
    //
    // 只有观测过的才有热度信息；没观测过的按「可能被用到」处理，
    // 因为新问题会触发新路由。
    struct Item {
        int32_t layer;
        int32_t expert;
        uint32_t heat;
    };
    std::vector<Item> items;
    items.reserve(static_cast<size_t>(n_layers) * 64);

    for (int32_t l = 0; l < n_layers; ++l) {
        for (int32_t e = 0; e < n_experts; ++e) {
            const uint32_t h = heat.count_of(l, e);
            if (h > 0) items.push_back({l, e, h});
        }
    }

    // 按热度降序
    std::sort(items.begin(), items.end(),
              [](const Item& a, const Item& b) {
                  if (a.heat != b.heat) return a.heat > b.heat;
                  if (a.layer != b.layer) return a.layer < b.layer;
                  return a.expert < b.expert;
              });

    // ---- 2. 按容量切三档 ----
    const int64_t vram_slots =
        (cfg.vram_bytes > 0) ? (cfg.vram_bytes / cfg.expert_bytes) : 0;
    const int64_t ram_slots =
        (cfg.ram_bytes > 0) ? (cfg.ram_bytes / cfg.expert_bytes) : 0;

    // 先把所有 (layer, expert) 建出来，默认 Disk
    const size_t total = static_cast<size_t>(n_layers) *
                         static_cast<size_t>(n_experts);
    std::vector<ExpertPlacement> all(total);
    for (int32_t l = 0; l < n_layers; ++l) {
        for (int32_t e = 0; e < n_experts; ++e) {
            auto& p = all[static_cast<size_t>(l) * n_experts + e];
            p.layer = l;
            p.expert = e;
            p.heat = heat.count_of(l, e);
            p.home = ExpertHome::Disk;
        }
    }

    // 热度排序后依次填显存、再填内存
    int64_t vi = 0;
    int64_t ri = 0;
    double total_heat = 0.0;
    double vram_heat = 0.0;
    for (const auto& it : items) total_heat += it.heat;

    for (const auto& it : items) {
        auto& p = all[static_cast<size_t>(it.layer) * n_experts + it.expert];
        if (vi < vram_slots) {
            p.home = ExpertHome::Vram;
            ++vi;
            vram_heat += it.heat;
        } else if (ri < ram_slots) {
            p.home = ExpertHome::Ram;
            ++ri;
        }
        // 其余保持 Disk
    }

    // ---- 3. 回填 by_layer_ 并统计 ----
    for (int32_t l = 0; l < n_layers; ++l) {
        auto& vec = by_layer_[static_cast<size_t>(l)];
        vec.reserve(static_cast<size_t>(n_experts));
        for (int32_t e = 0; e < n_experts; ++e) {
            const auto& p = all[static_cast<size_t>(l) * n_experts + e];
            vec.push_back(p);
            switch (p.home) {
                case ExpertHome::Vram:
                    ++stats_.n_vram;
                    stats_.vram_used += cfg.expert_bytes;
                    break;
                case ExpertHome::Ram:
                    ++stats_.n_ram;
                    stats_.ram_used += cfg.expert_bytes;
                    break;
                default:
                    ++stats_.n_disk;
                    break;
            }
        }
    }

    // ---- 4. 估算命中率 ----
    //
    // 显存命中率 = 显存里那些专家的热度 / 总热度。
    // 这是「假设未来路由分布与观测一致」的估计。
    stats_.expected_hit_rate =
        (total_heat > 0.0) ? (vram_heat / total_heat) : 0.0;

    return stats_;
}

std::string ExpertPlanner::describe() const {
    std::ostringstream os;
    os << "专家分层规划: 显存 " << stats_.n_vram << " 个 ("
       << (stats_.vram_used >> 20) << " MiB), RAM " << stats_.n_ram << " 个 ("
       << (stats_.ram_used >> 20) << " MiB), 磁盘 " << stats_.n_disk << " 个\n";
    os << "  预计显存命中率 "
       << static_cast<int>(stats_.expected_hit_rate * 100.0 + 0.5) << "%\n";
    return os.str();
}

}  // namespace dsv41
