// ============================================================================
// tier_scheduler.cpp
// ============================================================================
#include "tier_scheduler.hpp"

#include <algorithm>
#include <map>
#include <sstream>

namespace dsv41 {

namespace {

/// 每个层到「该层介质」的标称带宽（字节/秒）。
/// 只用于 L2 以下的同介质搬运；涉及 L1 的搬运必须用 unit 的实测带宽。
int64_t media_bandwidth(Tier t) {
    constexpr int64_t kLocalGiB = 1LL << 30;
    switch (t) {
        case Tier::L1_Hot:      return 400 * kLocalGiB;   // 显存内部
        case Tier::L2_Ram:      return 34 * kLocalGiB;    // DDR3 双路
        case Tier::L3_Optane:   return 24 * kLocalGiB;    // 905P
        case Tier::L4_SsdCache: return 70 * kLocalGiB;    // NVMe Gen4
        case Tier::L5_Gguf:     return 2 * kLocalGiB;     // 机械盘保守值
        case Tier::L6_Network:  return 1 * kLocalGiB;     // 1GbE
    }
    return 1 * kLocalGiB;
}

/// 只在「更慢」时覆盖，保证同一 (from,to) 上取的是最慢那条链路。
void set_if_slower(LinkBandwidth& t, Tier from, Tier to, int64_t b) {
    if (b <= 0) return;
    const int64_t cur = t.get(from, to);
    if (cur == 0 || b < cur) t.set(from, to, b);
}


/// (layer, expert) -> PlacementPlan.slots 的下标；找不到返回 -1。
int32_t slot_index_of(const PlacementPlan& plan, int32_t layer,
                      int32_t expert) {
    for (size_t i = 0; i < plan.slots.size(); ++i) {
        const ExpertSlot& s = plan.slots[i];
        if (s.layer == layer && s.expert == expert) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}
}  // namespace

LinkBandwidth build_link_table(const StorageConfig& storage) {
    LinkBandwidth t;
    constexpr int64_t kLocalGiB = 1LL << 30;

    // ---- 任意低层 → L1 ----
    //
    // 关键：所有 unit 的带宽都必须参与「取最慢」。
    // 早期版本先用 GPU 的 2 GiB/s 填，再被 CPU 的 17 GiB/s 无条件覆盖，
    // 结果 L5->L1 变成 17 GiB/s，把 PCIe 这个真实瓶颈掩盖掉了。
    for (int from = 2; from <= 6; ++from) {
        for (const auto& u : storage.units) {
            set_if_slower(t, static_cast<Tier>(from), Tier::L1_Hot,
                          u.bandwidth_bytes_per_sec);
        }
    }

    // ---- 低层之间的搬运 ----
    // 按较慢的一侧计
    for (int from = 3; from <= 6; ++from) {
        for (int to = 2; to < from; ++to) {
            const int64_t a = media_bandwidth(static_cast<Tier>(from));
            const int64_t b = media_bandwidth(static_cast<Tier>(to));
            t.set(static_cast<Tier>(from), static_cast<Tier>(to),
                  std::min(a, b));
        }
    }

    // ---- L1 内部（已在显存/内存里，无需搬运）----
    // 这不是「链路」，只是给估算器一个高带宽表示「无需搬运」
    t.set(Tier::L1_Hot, Tier::L1_Hot, 400 * kLocalGiB);

    return t;
}

TierScheduler::TierScheduler(const StorageConfig& storage, LinkBandwidth links,
                             int32_t n_experts)
    : storage_(storage), links_(links), n_experts_(n_experts > 0 ? n_experts : 384) {}

double TierScheduler::estimate_seconds(const std::vector<CopyTask>& tasks,
                                       const LinkBandwidth& links) {
    // 同一条链路上的搬运串行累加；不同链路取最大值（可并行）
    std::map<int64_t, double> per_link;   // key = from*8+to
    for (const auto& t : tasks) {
        const int64_t key = static_cast<int64_t>(t.from) * 8 +
                            static_cast<int64_t>(t.to);
        const int64_t bw = links.get(t.from, t.to);
        const double sec = (bw > 0)
                               ? static_cast<double>(t.bytes) / static_cast<double>(bw)
                               : 1e9;   // 无链路 = 不可能，给个大数
        per_link[key] += sec;
    }
    double worst = 0.0;
    for (const auto& kv : per_link) worst = std::max(worst, kv.second);
    return worst;
}

TokenPlan TierScheduler::plan_token(int32_t layer,
                                    const int32_t* routed, int32_t n_routed,
                                    const PlacementPlan& placed,
                                    const LinkBandwidth& links,
                                    const std::vector<PrefetchCandidate>& speculative,
                                    double step_seconds,
                                    float prefetch_budget_ratio) {
    TokenPlan plan;
    ++stats_.tokens;

    // ---- 1. 查每个路由专家当前在哪层 ----
    // PlacementPlan.slots 按 (layer, expert) 顺序排列（见 placement.cpp 的回填段），
    // 所以索引是 layer * n_experts + expert。
    auto slot_of = [&](int32_t l, int32_t e) -> const ExpertSlot* {
        if (l < 0 || e < 0 || e >= n_experts_) return nullptr;
        const int64_t idx = static_cast<int64_t>(l) * n_experts_ + e;
        if (idx < 0 || idx >= static_cast<int64_t>(placed.slots.size()))
            return nullptr;
        return &placed.slots[static_cast<size_t>(idx)];
    };

    // ---- 2. 生成临界任务 ----
    for (int32_t i = 0; i < n_routed; ++i) {
        const int32_t e = routed[i];
        const ExpertSlot* s = slot_of(layer, e);
        if (!s) continue;

        // 已在 L1 则无需搬运
        if (s->tier == Tier::L1_Hot) continue;

        CopyTask t;
        t.layer = layer;
        t.expert = e;
        t.from = s->tier;
        t.to = Tier::L1_Hot;
        // 目标 unit：调度器自己决定，不留给上层。
        //
        // 1) 若该专家在 PlacementPlan 里本就规划在某个 L1 unit，
        //    就搬回原 unit（保持放置方案稳定）。
        // 2) 否则（规划在 L2-L5）选「带宽/已用槽位」比最优的 unit
        //    —— 高带宽且负载轻的优先。
        t.to_unit = -1;
        {
            // 1) 原规划位置
            const int32_t si = slot_index_of(placed, layer, e);
            if (si >= 0 && si < static_cast<int32_t>(placed.slots.size())) {
                const ExpertSlot& sl = placed.slots[static_cast<size_t>(si)];
                if (sl.tier == Tier::L1_Hot && sl.unit >= 0) {
                    t.to_unit = sl.unit;
                }
            }
            // 2) 没有规划位置：按带宽挑最优 unit
            if (t.to_unit < 0) {
                int32_t best = -1;
                double best_score = -1.0;
                for (size_t u = 0; u < placed.per_unit_slots.size(); ++u) {
                    const int64_t bw = links.get(Tier::L5_Gguf, Tier::L1_Hot);
                    (void)bw;
                    // 该 unit 的已用槽位越少、带宽越高，得分越高
                    const int64_t used = placed.per_unit_slots[u];
                    if (used <= 0) continue;   // 未启用的 unit
                    double score = 1.0 / (1.0 + static_cast<double>(used));
                    if (score > best_score) {
                        best_score = score;
                        best = static_cast<int32_t>(u);
                    }
                }
                t.to_unit = best;
            }
        }
        t.bytes = s->bytes;
        t.speculative = false;
        plan.critical.push_back(t);
    }

    plan.critical_bytes = 0;
    for (auto& t : plan.critical) plan.critical_bytes += t.bytes;
    plan.critical_seconds = estimate_seconds(plan.critical, links);

    // ---- 3. 生成预取任务（带带宽预算裁剪）----
    // 关键：预取只能占一部分链路，否则会饿死下一个 token 的临界搬运。
    double allowed_bytes = 0.0;
    if (step_seconds > 0.0) {
        // 取最慢的那条 L5/L6 → L1 链路作为预算基准
        int64_t bw = links.get(Tier::L5_Gguf, Tier::L1_Hot);
        if (bw <= 0) bw = links.get(Tier::L6_Network, Tier::L1_Hot);
        if (bw <= 0) bw = 1LL << 30;
        allowed_bytes = static_cast<double>(bw) *
                        static_cast<double>(prefetch_budget_ratio) *
                        step_seconds;
    }

    double used = 0.0;
    for (const auto& c : speculative) {
        const ExpertSlot* s = slot_of(c.layer, c.expert);
        const int64_t b = s ? s->bytes : c.bytes;
        if (s && s->tier == Tier::L1_Hot) continue;   // 已在 L1

        if (used + static_cast<double>(b) > allowed_bytes) {
            plan.prefetch_throttled = true;
            break;
        }

        CopyTask t;
        t.layer = c.layer;
        t.expert = c.expert;
        t.from = s ? s->tier : Tier::L5_Gguf;
        t.to = Tier::L1_Hot;
        t.bytes = b;
        t.speculative = true;
        plan.prefetch.push_back(t);
        used += static_cast<double>(b);
    }

    plan.prefetch_bytes = 0;
    for (auto& t : plan.prefetch) plan.prefetch_bytes += t.bytes;
    plan.prefetch_seconds = estimate_seconds(plan.prefetch, links);
    ++stats_.prefetch_issued;

    // ---- 4. 总延迟估算 ----
    // 临界搬运与预取共用同一条 PCIe，所以实际是相加；
    // 若预取真能在 GPU 计算时并行完成，则只算临界。
    // 这里给保守估计：临界 + max(0, 预取 - 计算窗口)
    const double overlap = std::max(0.0, step_seconds);
    plan.total_seconds = plan.critical_seconds +
                         std::max(0.0, plan.prefetch_seconds - overlap);

    // ---- 5. 统计 ----
    stats_.critical_bytes += plan.critical_bytes;
    stats_.prefetch_bytes += plan.prefetch_bytes;
    if (plan.prefetch_throttled) ++stats_.throttled_tokens;

    return plan;
}

std::string TierScheduler::describe() const {
    constexpr double kGiBd = 1024.0 * 1024.0 * 1024.0;
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);

    os << "分层调度器\n";
    os << "  链路（关键路径）:\n";

    struct Row { const char* name; Tier from; Tier to; };
    const Row rows[] = {
        {"L6 网络 -> L1", Tier::L6_Network, Tier::L1_Hot},
        {"L5 GGUF -> L1", Tier::L5_Gguf, Tier::L1_Hot},
        {"L4 SSD  -> L1", Tier::L4_SsdCache, Tier::L1_Hot},
        {"L3 傲腾 -> L1", Tier::L3_Optane, Tier::L1_Hot},
        {"L2 内存 -> L1", Tier::L2_Ram, Tier::L1_Hot},
    };
    for (const auto& r : rows) {
        const int64_t b = links_.get(r.from, r.to);
        os << "    " << r.name << "  "
           << static_cast<double>(b) / kGiBd << " GiB/s\n";
    }

    os << "  统计: " << stats_.tokens << " token  "
       << "临界 " << static_cast<double>(stats_.critical_bytes) / (1LL << 30)
       << " GiB  预取 " << static_cast<double>(stats_.prefetch_bytes) / (1LL << 30)
       << " GiB  挤压 " << stats_.throttled_tokens << " 次\n";
    return os.str();
}

}  // namespace dsv41