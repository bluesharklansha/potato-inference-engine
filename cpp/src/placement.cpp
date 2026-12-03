// ============================================================================
// placement.cpp —— 专家放置
//
// 两条路径：
//   定长布局：容量判定是一次除法，槽位字节恒等。这是 UD-IQ1_S / Q2_K 的路径。
//   变长布局：容量判定是累加，槽位字节逐个记录。这是 UD-IQ3_XXS 的路径。
//
// 变长路径的时间复杂度仍是 O(槽位总数)，15360 个槽在本机 <1ms，
// 代价主要在代码结构而不是运行时。
// ============================================================================
#include "placement.hpp"

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace dsv41 {

namespace {

/// 按权重把 total 切成整数份，保证总和精确等于 total。
///
/// 朴素 int(total*w) 会因截断丢单位，且权重相等时可能给出不一致结果。
/// 最大余额法保证：权重相等 → 结果相等或只差 1。
std::vector<int64_t> largest_remainder(int64_t total,
                                       const std::vector<double>& weights) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0 || total <= 0) return out;

    double wsum = 0.0;
    for (double w : weights) wsum += w;
    if (wsum <= 0.0) {
        // 退化：均分
        for (size_t i = 0; i < n; ++i) out[i] = total / static_cast<int64_t>(n);
        int64_t rem = total - std::accumulate(out.begin(), out.end(), int64_t{0});
        for (int64_t i = 0; i < rem; ++i)
            out[i % static_cast<int64_t>(n)] += 1;
        return out;
    }

    std::vector<double> raw(n);
    int64_t base_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        raw[i] = static_cast<double>(total) * (weights[i] / wsum);
        out[i] = static_cast<int64_t>(raw[i]);
        base_sum += out[i];
    }

    int64_t rem = total - base_sum;
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const double fa = raw[a] - static_cast<double>(out[a]);
        const double fb = raw[b] - static_cast<double>(out[b]);
        if (fa != fb) return fa > fb;
        return a < b;  // 稳定：同余数按 id，保证可复现
    });
    for (int64_t i = 0; i < rem; ++i) out[order[i % n]] += 1;
    return out;
}

/// 定长：一个 unit 能装多少个槽位
int64_t capacity_slots_uniform(int64_t capacity_bytes, int64_t bytes_per_slot) {
    if (bytes_per_slot <= 0) return 0;
    return capacity_bytes / bytes_per_slot;
}

/// 变长：一个 unit 按物理顺序能装多少个槽位（首个装不下即停）
///
/// 专家必须整体落位，不能跨 unit，所以不能「跳过大的装小的」——
/// 跳过会破坏顺序，而顺序对应层号，层号决定调用次序。
/// 因此这里就是顺序累加，遇到装不下的就停。
int64_t capacity_slots_var(const ExpertLayout& layout,
                           int32_t n_layers,
                           int32_t n_experts,
                           int64_t capacity_bytes,
                           int64_t start_layer,
                           int64_t start_expert) {
    int64_t used = 0;
    int64_t count = 0;
    for (int32_t l = static_cast<int32_t>(start_layer); l < n_layers; ++l) {
        const int64_t b = layout.bytes_of(l, 0);
        if (b <= 0) continue;  // 该层无专家
        const int32_t first = (l == start_layer)
                                  ? static_cast<int32_t>(start_expert) : 0;
        for (int32_t e = first; e < n_experts; ++e) {
            if (used + b > capacity_bytes) return count;
            used += b;
            ++count;
        }
    }
    return count;
}

}  // namespace

std::string PlacementPlan::summary() const {
    std::ostringstream os;
    const int64_t total = static_cast<int64_t>(slots.size());
    if (!total) return "(空规划)";

    constexpr double kGiBFactor = 1024.0 * 1024.0 * 1024.0;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "专家槽位 " << total << "（"
       << (uniform_layout ? "定长" : "变长") << "布局）\n";

    static const char* kNames[7] = {"", "L1 热层", "L2 内存", "L3 傲腾",
                                    "L4 SSD缓存", "L5 GGUF", "L6 网络"};
    for (int t = 1; t <= 6; ++t) {
        if (!slots_in_tier[t]) continue;
        os << "  " << kNames[t] << "  " << slots_in_tier[t] << " 槽  "
           << static_cast<double>(bytes_in_tier[t]) / kGiBFactor << " GiB  "
           << (100.0 * slots_in_tier[t] / total) << "%\n";
    }

    for (size_t u = 0; u < per_unit_slots.size(); ++u) {
        os << "  unit" << u << "  " << per_unit_slots[u] << " 槽  "
           << static_cast<double>(per_unit_bytes[u]) / kGiBFactor
           << " GiB  占可用 "
           << (unit_fill_ratio[u] * 100.0) << "%\n";
    }
    return os.str();
}

PlacementPlan plan_placement(const ModelConfig& cfg,
                             const StorageConfig& storage,
                             const QuantFormat& fmt) {
    auto layout = make_layout(cfg, fmt);
    const bool uniform = layout->is_uniform();
    return plan_placement(cfg, storage, *layout, uniform);
}

PlacementPlan plan_placement(const ModelConfig& cfg,
                             const StorageConfig& storage,
                             const ExpertLayout& layout,
                             bool /*uniform_layout_unused*/) {
    PlacementPlan plan;
    // 以布局自身的属性为准，不信调用方传的标志。
    // 之前有过调用方传 true 而布局实际是变长的情况，
    // 结果容量按除法算、槽位按变长填，字节超容量。
    const bool uniform_layout = layout.is_uniform();
    plan.uniform_layout = uniform_layout;

    const int64_t total_slots = cfg.total_expert_slots();
    const int32_t n_layers = cfg.num_hidden_layers;
    const int32_t n_experts = cfg.n_routed_experts;

    const size_t nu = storage.units.size();
    plan.per_unit_slots.assign(nu, 0);
    plan.per_unit_bytes.assign(nu, 0);
    plan.unit_fill_ratio.assign(nu, 0.0);

    // ---- 各 unit 的物理容量（槽位数）----
    //
    // 变长时必须从「全局游标」的当前位置开始算，不能总从 (0,0) 开始。
    // 否则每个 unit 都按「从第 0 个专家起」算容量，会把同一个大专家
    // 重复计进多个 unit，导致后面的单元实际字节超容量。
    std::vector<int64_t> phys(nu, 0);
    {
        int64_t walk = 0;   // 已计入各 unit 的槽位数
        for (size_t i = 0; i < nu; ++i) {
            double cap = static_cast<double>(storage.units[i].capacity_bytes);
            if (storage.units[i].is_gpu()) cap *= storage.vram_weight_fraction;
            const int64_t cap_bytes = static_cast<int64_t>(cap);

            int64_t n;
            if (uniform_layout) {
                n = capacity_slots_uniform(cap_bytes, layout.uniform_bytes());
            } else {
                // 从 walk 处对应的 (layer, expert) 开始顺序装箱
                const int64_t sl = walk / n_experts;
                const int64_t se = walk % n_experts;
                n = capacity_slots_var(layout, n_layers, n_experts,
                                       cap_bytes, sl, se);
            }
            if (walk + n > total_slots) n = total_slots - walk;
            if (n < 0) n = 0;
            phys[i] = n;
            walk += n;
            if (walk >= total_slots) break;
        }
    }

    // ---- 分配槽位数量 ----
    std::vector<int64_t> caps(nu, 0);
    if (nu > 0) {
        if (storage.split_policy == SplitPolicy::Uniform) {
            caps = phys;
        } else {
            // PRIORITY：
            //  1) 显存单元先全额填满。显存是唯一不走 PCIe 的低延迟层。
            //
            //     注意：**不按带宽加权**。
            //     带宽决定的是「搬运代价」，而放置策略是：
            //       低带宽卡 -> 路由层/共享专家/热专家（常驻，不搬）
            //       高带宽卡 -> 冷的路由专家（需要频繁 H2D）
            //     这个划分由上层（Transformer/ExpertCache）决定，
            //     placement 只负责把容量填满。
            //  2) 剩余槽位在 CPU 单元间按 effective_score 加权。
            int64_t remaining = total_slots;
            for (size_t i = 0; i < nu; ++i) {
                if (!storage.units[i].is_gpu()) continue;
                caps[i] = std::min(phys[i], remaining);
                remaining -= caps[i];
            }

            if (remaining > 0) {
                std::vector<double> cw(nu, 0.0);
                bool any = false;
                for (size_t i = 0; i < nu; ++i) {
                    if (storage.units[i].is_gpu()) continue;
                    if (phys[i] <= 0) continue;
                    cw[i] = std::max(1e-9,
                        storage.units[i].effective_score(
                            layout.uniform_bytes() > 0 ? layout.uniform_bytes()
                                                       : 1,
                            total_slots));
                    any = true;
                }
                if (any) {
                    auto share = largest_remainder(remaining, cw);
                    for (size_t i = 0; i < nu; ++i) {
                        if (storage.units[i].is_gpu()) continue;
                        caps[i] += std::max<int64_t>(
                            0, std::min(share[i], phys[i] - caps[i]));
                    }
                }
            }
        }
    }

    // 总数不得超过槽位总数
    int64_t cap_total = std::accumulate(caps.begin(), caps.end(), int64_t{0});
    if (cap_total > total_slots) {
        std::vector<double> w(nu);
        for (size_t i = 0; i < nu; ++i) w[i] = static_cast<double>(caps[i]);
        caps = largest_remainder(total_slots, w);
    }

    // ---- 生成 L1 槽位 ----
    // 用「全局槽位游标」按 (layer, expert) 顺序推进。
    // 若某 unit 的容量因变长而没装完当前层，就把该层剩下的槽位
    // 继续留在本 unit —— 这保证同一个 unit 内部的槽位是连续的一段，
    // 与 GGUF 里专家的物理排布一致。
    auto slot_bytes = [&](int32_t l, int32_t e) -> int64_t {
        return layout.bytes_of(l, e);
    };

    plan.slots.reserve(static_cast<size_t>(total_slots));

    int64_t cursor = 0;   // 已产出的槽位总数

    // ---- 生成 L1 槽位（层内轮转）----
    //
    // 关键修正（用户明确要求）：
    //   「专家被拆分到不同的卡而不是层被拆分到不同的卡」
    //
    // 原实现让每个 unit 连续取一段 (layer, expert) 区间：
    //   unit0 = 层0 全部 384 + 层1 前 186，unit1 从层 1 后半开始
    //   —— 这等于把层切开，卡间形成串联，正是要避免的。
    //
    // 现在改为：同一层的专家按 e % nu 轮流分配，
    // 于是层 0 的 384 个专家均匀撒到所有 unit，卡间是并联关系。
    //
    // 代价：槽位不再是 GGUF 里的连续物理段，单次 H2D 可能变成
    // 多次小拷贝。但专家本来就是稀疏命中的（每 token 6 个），
    // 分散存放不影响单专家搬运的连续性 —— 一个专家仍然完整在
    // 一个 unit 里，只是相邻专家不在一张卡上。
    {
        std::vector<int64_t> unit_used(nu, 0);   // 各 unit 已用字节
        std::vector<int32_t> unit_slots(nu, 0);  // 各 unit 已用槽位

        // 按 (layer 优先, 层内按专家轮流) 的顺序遍历全部槽位
        for (int64_t idx = 0; idx < total_slots; ++idx) {
            const int32_t l = static_cast<int32_t>(idx / n_experts);
            const int32_t e = static_cast<int32_t>(idx % n_experts);
            const int64_t b = slot_bytes(l, e);
            if (b <= 0) continue;

            // 候选顺序：从 e % nu 开始轮转，保证层内均匀
            int32_t chosen = -1;
            for (int32_t k = 0; k < static_cast<int32_t>(nu); ++k) {
                const int32_t u = (e + k) % static_cast<int32_t>(nu);
                if (unit_slots[static_cast<size_t>(u)] >=
                    caps[static_cast<size_t>(u)]) {
                    continue;
                }
                // 容量上限要算上 vram_weight_fraction：
                // 显存要留一部分给 KV/激活/框架，不能全给专家权重。
                // 早期版本只看 capacity_bytes，导致 unit 超容量。
                const auto& un_u = storage.units[static_cast<size_t>(u)];
                const double frac =
                    un_u.is_gpu() ? storage.vram_weight_fraction : 1.0;
                const int64_t eff_cap = static_cast<int64_t>(
                    static_cast<double>(un_u.capacity_bytes) * frac);
                if (unit_used[static_cast<size_t>(u)] + b > eff_cap) {
                    continue;
                }
                chosen = u;
                break;
            }

            if (chosen < 0) break;   // 所有 unit 都满了

            ExpertSlot s;
            s.tier = Tier::L1_Hot;
            s.unit = chosen;
            s.bytes = b;
            plan.slots.push_back(s);

            unit_used[static_cast<size_t>(chosen)] += b;
            ++unit_slots[static_cast<size_t>(chosen)];
            ++cursor;
        }

        for (size_t u = 0; u < nu; ++u) {
            plan.per_unit_slots[u] = unit_slots[u];
            plan.per_unit_bytes[u] = unit_used[u];
            const auto& un = storage.units[u];
            if (un.capacity_bytes > 0) {
                plan.unit_fill_ratio[u] =
                    static_cast<double>(unit_used[u]) /
                    static_cast<double>(un.capacity_bytes);
            }
        }
    }

    // ---- 剩余槽位：L2 → L3 → L4 → L5 ----
    // 变长时逐槽填真实字节；定长时按统一值。
    auto push_rest = [&](Tier tier, int64_t max_count) -> int64_t {
        int64_t n = 0;
        while (n < max_count && cursor < total_slots) {
            const int32_t l = static_cast<int32_t>(cursor / n_experts);
            const int32_t e = static_cast<int32_t>(cursor % n_experts);
            ExpertSlot s;
            s.tier = tier;
            s.bytes = slot_bytes(l, e);
            plan.slots.push_back(s);
            ++cursor;
            ++n;
        }
        return n;
    };

    // L2：内存（先扣掉 NUMA 单元已占的部分，避免同一块内存算两次）
    int64_t numa_occupied = 0;
    for (size_t u = 0; u < nu; ++u) {
        if (!storage.units[u].is_gpu()) numa_occupied += plan.per_unit_bytes[u];
    }
    const int64_t l2_budget =
        std::max<int64_t>(0, storage.ram_budget_bytes - numa_occupied);
    if (l2_budget > 0) {
        int64_t n_l2;
        if (uniform_layout) {
            n_l2 = std::min<int64_t>(l2_budget / std::max<int64_t>(1, layout.uniform_bytes()),
                                     total_slots - cursor);
        } else {
            // 变长：累加直到超预算
            n_l2 = 0;
            int64_t used = 0;
            int64_t c = cursor;
            while (c < total_slots) {
                const int64_t b = slot_bytes(static_cast<int32_t>(c / n_experts),
                                             static_cast<int32_t>(c % n_experts));
                if (used + b > l2_budget) break;
                used += b;
                ++c;
                ++n_l2;
            }
        }
        push_rest(Tier::L2_Ram, n_l2);
    }

    // L3：傲腾（可设 0）
    if (storage.optane.enabled()) {
        int64_t n3;
        if (uniform_layout) {
            n3 = std::min<int64_t>(
                storage.optane.capacity_bytes / std::max<int64_t>(1, layout.uniform_bytes()),
                total_slots - cursor);
        } else {
            n3 = 0;
            int64_t used = 0;
            int64_t c = cursor;
            while (c < total_slots) {
                const int64_t b = slot_bytes(static_cast<int32_t>(c / n_experts),
                                             static_cast<int32_t>(c % n_experts));
                if (used + b > storage.optane.capacity_bytes) break;
                used += b;
                ++c;
                ++n3;
            }
        }
        push_rest(Tier::L3_Optane, n3);
    }

    // L4：SSD 缓存（可设 0）
    if (storage.ssd_cache.enabled()) {
        int64_t n4;
        if (uniform_layout) {
            n4 = std::min<int64_t>(
                storage.ssd_cache.capacity_bytes / std::max<int64_t>(1, layout.uniform_bytes()),
                total_slots - cursor);
        } else {
            n4 = 0;
            int64_t used = 0;
            int64_t c = cursor;
            while (c < total_slots) {
                const int64_t b = slot_bytes(static_cast<int32_t>(c / n_experts),
                                             static_cast<int32_t>(c % n_experts));
                if (used + b > storage.ssd_cache.capacity_bytes) break;
                used += b;
                ++c;
                ++n4;
            }
        }
        push_rest(Tier::L4_SsdCache, n4);
    }

    // L5 / L6：GGUF 与网络。
    //
    // 默认全部进 L5（本地 GGUF）。
    //
    // 若显式启用 L6（network.enabled && base_url 非空），
    // 则按 L5 的本地容量切一刀：装得下的留 L5，装不下的归 L6 ——
    // 表示这些专家在推理时需要从网络 range 拉取。
    //
    // 注意：**L6 只做调度标记，没有实现任何网络协议**。
    // tier_of() 会如实返回 L6，sharded 统计也会把它计入，
    // 但实际搬运仍由 ExpertStream 从本地 mmap 读。
    // 协议实现（HTTP/FTP/WebDAV range）留作后续，见交接文档待办。
    const int64_t rest = total_slots - cursor;
    if (storage.network.enabled && !storage.network.base_url.empty()) {
        // L5 的容量按「GGUF 所在介质的可用空间」估算。
        // 没有显式配置时用 ssd_cache 容量兜底；都没有就 0（全进 L6）。
        int64_t l5_capacity = storage.ssd_cache.capacity_bytes;
        if (l5_capacity <= 0) {
            l5_capacity = storage.network.cache_capacity_bytes;
        }

        int64_t n5 = 0;
        if (l5_capacity > 0) {
            if (uniform_layout) {
                n5 = std::min<int64_t>(
                    l5_capacity / std::max<int64_t>(1, layout.uniform_bytes()),
                    rest);
            } else {
                int64_t used = 0;
                int64_t c = cursor;
                while (c < total_slots) {
                    const int64_t b = slot_bytes(
                        static_cast<int32_t>(c / n_experts),
                        static_cast<int32_t>(c % n_experts));
                    if (used + b > l5_capacity) break;
                    used += b;
                    ++c;
                    ++n5;
                }
            }
        }
        push_rest(Tier::L5_Gguf, n5);
        push_rest(Tier::L6_Network, rest - n5);
    } else {
        push_rest(Tier::L5_Gguf, rest);
    }

    // ---- 回填 (layer, expert) 坐标 ----
    for (size_t i = 0; i < plan.slots.size(); ++i) {
        plan.slots[i].layer =
            static_cast<int32_t>(i / static_cast<size_t>(n_experts));
        plan.slots[i].expert =
            static_cast<int32_t>(i % static_cast<size_t>(n_experts));
    }

    // ---- 统计 ----
    for (const auto& s : plan.slots) {
        const int t = static_cast<int>(s.tier);
        if (t >= 0 && t < 7) {
            plan.bytes_in_tier[t] += s.bytes;
            plan.slots_in_tier[t] += 1;
        }
    }

    return plan;
}

}  // namespace dsv41
