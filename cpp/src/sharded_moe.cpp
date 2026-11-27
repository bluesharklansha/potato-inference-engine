// ============================================================================
// sharded_moe.cpp
// ============================================================================
#include "sharded_moe.hpp"

#include <algorithm>
#include <sstream>

namespace dsv41 {

bool ShardedMoE::init(const ModelConfig& cfg, const StorageConfig& storage,
                      const QuantFormat& fmt, int32_t n_experts,
                      std::string* error) {
    initialized_ = false;
    n_experts_ = (n_experts > 0) ? n_experts : cfg.n_routed_experts;
    storage_ = storage;

    if (n_experts_ <= 0) {
        if (error) *error = "n_experts 必须为正";
        return false;
    }

    // 生成放置方案。
    // plan_placement 内部按「填满 L1 四整体 → L2 → L3 → L4 → L5」分配，
    // 并把单个专家整体放进某个 unit（不拆分）。
    plan_ = plan_placement(cfg, storage, fmt);

    // 建 (layer, expert) → slots 下标的索引。
    //
    // plan_.slots 里每个元素是 (layer, expert)，但不保证按层排好序，
    // 所以这里按实际 layer 数建一张扁平表，查找 O(1)。
    const int32_t n_layers = cfg.num_hidden_layers;
    if (n_layers <= 0) {
        if (error) *error = "num_hidden_layers 必须为正";
        return false;
    }
    n_layers_indexed_ = n_layers;
    slot_index_.assign(
        static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts_), -1);
    for (size_t i = 0; i < plan_.slots.size(); ++i) {
        const ExpertSlot& s = plan_.slots[i];
        if (s.layer < 0 || s.layer >= n_layers) continue;
        if (s.expert < 0 || s.expert >= n_experts_) continue;
        const size_t idx = static_cast<size_t>(s.layer) *
                               static_cast<size_t>(n_experts_) +
                           static_cast<size_t>(s.expert);
        slot_index_[idx] = static_cast<int32_t>(i);
    }

    // 调度器。链路表由 storage 推导（含每 unit 的实测带宽）。
    LinkBandwidth links = build_link_table(storage);
    sched_.reset(new TierScheduler(storage, links, n_experts_));

    stats_ = ShardStats{};
    stats_.per_unit_assignments.assign(storage.units.size(), 0);
    initialized_ = true;
    return true;
}

Tier ShardedMoE::tier_of(int32_t layer, int32_t expert) const {
    if (!initialized_) return Tier::L5_Gguf;
    if (layer < 0 || layer >= n_layers_indexed_) return Tier::L5_Gguf;
    if (expert < 0 || expert >= n_experts_) return Tier::L5_Gguf;
    const size_t idx = static_cast<size_t>(layer) *
                           static_cast<size_t>(n_experts_) +
                       static_cast<size_t>(expert);
    const int32_t si = slot_index_[idx];
    if (si < 0 || si >= static_cast<int32_t>(plan_.slots.size())) {
        return Tier::L5_Gguf;
    }
    return plan_.slots[static_cast<size_t>(si)].tier;
}

int32_t ShardedMoE::unit_of(int32_t layer, int32_t expert) const {
    if (!initialized_) return -1;
    if (layer < 0 || layer >= n_layers_indexed_) return -1;
    if (expert < 0 || expert >= n_experts_) return -1;
    const size_t idx = static_cast<size_t>(layer) *
                           static_cast<size_t>(n_experts_) +
                       static_cast<size_t>(expert);
    const int32_t si = slot_index_[idx];
    if (si < 0 || si >= static_cast<int32_t>(plan_.slots.size())) return -1;
    return plan_.slots[static_cast<size_t>(si)].unit;
}

int64_t ShardedMoE::expert_bytes(int32_t layer, int32_t expert) const {
    if (!initialized_) return 0;
    if (layer < 0 || layer >= n_layers_indexed_) return 0;
    if (expert < 0 || expert >= n_experts_) return 0;
    const size_t idx = static_cast<size_t>(layer) *
                           static_cast<size_t>(n_experts_) +
                       static_cast<size_t>(expert);
    const int32_t si = slot_index_[idx];
    if (si < 0 || si >= static_cast<int32_t>(plan_.slots.size())) return 0;
    return plan_.slots[static_cast<size_t>(si)].bytes;
}

TokenPlan ShardedMoE::plan(int32_t layer, const int32_t* routed,
                           int32_t n_routed, double step_seconds,
                           const std::vector<PrefetchCandidate>& spec) {
    TokenPlan empty;
    if (!initialized_ || !sched_ || !routed || n_routed <= 0) return empty;

    // 调度器需要链路表；这里每次重建，因为 unit 状态理论上可变。
    // （实测开销可忽略：build_link_table 只是 8x8 表赋值）
    LinkBandwidth links = build_link_table(storage_);

    TokenPlan p = sched_->plan_token(layer, routed, n_routed, plan_, links,
                                     spec, step_seconds);

    // 统计：按计划把每个专家归类为「命中 L1」或「需要搬运」
    for (int32_t i = 0; i < n_routed; ++i) {
        const Tier t = tier_of(layer, routed[i]);
        if (t == Tier::L1_Hot) {
            ++stats_.hits_l1;
        } else {
            ++stats_.misses;
        }
        const int32_t u = unit_of(layer, routed[i]);
        if (u >= 0 &&
            u < static_cast<int32_t>(stats_.per_unit_assignments.size())) {
            ++stats_.per_unit_assignments[static_cast<size_t>(u)];
        }
    }
    stats_.est_critical_seconds += p.critical_seconds;
    stats_.est_prefetch_seconds += p.prefetch_seconds;
    ++stats_.layers;

    return p;
}

void ShardedMoE::note_move(int32_t to_unit, int64_t bytes, bool was_hit) {
    stats_.bytes_moved += bytes;
    if (was_hit) {
        // 命中不应产生搬运；记下来便于发现 placement 与实际行为不一致
        ++stats_.hits_l1;
    } else {
        ++stats_.misses;
    }
    ++stats_.tokens;
    if (to_unit >= 0 &&
        to_unit < static_cast<int32_t>(stats_.per_unit_assignments.size())) {
        ++stats_.per_unit_assignments[static_cast<size_t>(to_unit)];
    }
}

std::string ShardedMoE::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    if (!initialized_) {
        os << "ShardedMoE: 未初始化\n";
        return os.str();
    }
    os << "ShardedMoE: " << plan_.slots.size() << " 个专家槽位, "
       << storage_.units.size() << " 个 L1 单元\n";
    os << "  放置: " << (plan_.uniform_layout ? "定长" : "变长") << "\n";
    for (size_t i = 0; i < storage_.units.size(); ++i) {
        os << "  单元 " << i << ": "
           << static_cast<double>(plan_.per_unit_bytes[i]) / (1024.0 * 1024.0)
           << " MiB, " << plan_.per_unit_slots[i] << " 槽, 填充 "
           << (plan_.unit_fill_ratio[i] * 100.0) << "%\n";
    }
    os << "  各层字节:";
    for (int t = 1; t <= 6; ++t) {
        os << " L" << t << "="
           << static_cast<double>(plan_.bytes_in_tier[t]) / (1024.0 * 1024.0)
           << "MiB/" << plan_.slots_in_tier[t] << "槽";
    }
    os << "\n";
    os << "  统计: 命中 L1 " << stats_.hits_l1 << " 次, 需要搬运 "
       << stats_.misses << " 次, 命中率 "
       << (stats_.l1_hit_rate() * 100.0) << "%\n";
    os << "  搬运 " << static_cast<double>(stats_.bytes_moved) /
                            (1024.0 * 1024.0) << " MiB\n";
    os << "  预估临界 " << stats_.est_critical_seconds << " 秒, 预取 "
       << stats_.est_prefetch_seconds << " 秒\n";
    if (!stats_.per_unit_assignments.empty()) {
        os << "  各 unit 分到的专家次数:";
        for (int64_t v : stats_.per_unit_assignments) os << " " << v;
        os << "\n";
    }
    return os.str();
}

}  // namespace dsv41
