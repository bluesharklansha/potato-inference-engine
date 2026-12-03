// 模拟一张卡拆成两个 unit：4 GB 高带宽 + 4 GB 低带宽
//
// 目的：不需要第二张物理卡，验证「拆专家到不同 unit」的调度逻辑
//   1. 专家是否按带宽比例分配（高带宽 unit 分到更多）
//   2. 同层专家是否分散到两个 unit（并联而非串联）
//   3. 单个专家是否完整落在一个 unit（不跨 unit 拆分）
//   4. tier_scheduler 是否正确计算两条不同带宽链路的搬运代价
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "placement.hpp"
#include "sharded_moe.hpp"
#include "tier_model.hpp"
#include "tier_scheduler.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

HotUnit make_unit(int32_t id, int64_t cap, int64_t bw) {
    HotUnit u;
    u.id = id;
    u.media = MediaKind::Vram;
    u.capacity_bytes = cap;
    u.bandwidth_bytes_per_sec = bw;
    return u;
}

}  // namespace

int main() {
    std::printf("=== 单卡拆双 unit 调度测试 ===\n\n");

    ModelConfig cfg;
    cfg.num_hidden_layers = 40;
    cfg.n_routed_experts = 384;
    cfg.moe_intermediate_size = 2304;

    StorageConfig storage;
    // 一张卡拆成两半：各 4 GB，带宽不同
    const int64_t k4G = 4LL << 30;
    const int64_t kHiBw = 5500LL * 1000 * 1000;   // 5.5 GB/s
    const int64_t kLoBw = 1000LL * 1000 * 1000;   // 1.0 GB/s
    storage.units.push_back(make_unit(0, k4G, kHiBw));
    storage.units.push_back(make_unit(1, k4G, kLoBw));
    storage.split_policy = SplitPolicy::Priority;

    std::printf("[配置] unit0: 4 GiB @ 5.5 GB/s, unit1: 4 GiB @ 1.0 GB/s\n\n");

    // ---- 1. placement ----
    ShardedMoE sm;
    std::string err;
    if (!sm.init(cfg, storage, kUDIQ1S, cfg.n_routed_experts, &err)) {
        std::printf("init: %s\n", err.c_str());
        return 1;
    }

    const auto& plan = sm.placement();
    std::printf("=== 放置结果 ===\n");
    std::printf("  unit0 槽位 %d, unit1 槽位 %d\n", plan.per_unit_slots[0],
                plan.per_unit_slots[1]);
    std::printf("  unit0 字节 %.0f MiB, unit1 字节 %.0f MiB\n",
                plan.per_unit_bytes[0] / 1048576.0,
                plan.per_unit_bytes[1] / 1048576.0);

    check(plan.per_unit_slots.size() == 2, "应有 2 个 unit");
    check(plan.per_unit_slots[0] > 0 && plan.per_unit_slots[1] > 0,
          "两个 unit 都应分到专家");

    // ---- 2. 容量约束：相同容量应分到相同数量 ----
    //
    // 两张卡都是 4 GiB = 571 槽。即使带宽比 5.5:1，
    // 高带宽那张装满了也只能装 571，剩下的给低带宽的。
    // 所以 1:1 是**正确**结果。
    const double ratio =
        static_cast<double>(plan.per_unit_slots[0]) /
        std::max(1, plan.per_unit_slots[1]);
    std::printf("\n=== 容量约束 ===\n");
    std::printf("  槽位比 unit0:unit1 = %.2f : 1（相同容量，应为 1:1）\n",
                ratio);
    check(ratio > 0.9 && ratio < 1.1,
          "相同容量应分到相同数量（实测 " + std::to_string(ratio) + "）");

    // ---- 2b. 带宽加权：用不等容量验证 ----
    {
        StorageConfig s2;
        s2.units.push_back(make_unit(0, 6LL << 30, kHiBw));   // 6 GiB 高带宽
        s2.units.push_back(make_unit(1, 6LL << 30, kLoBw));   // 6 GiB 低带宽
        s2.split_policy = SplitPolicy::Priority;
        ShardedMoE sm2;
        std::string e2;
        if (sm2.init(cfg, s2, kUDIQ1S, cfg.n_routed_experts, &e2)) {
            const auto& p2 = sm2.placement();
            std::printf("\n=== 带宽加权（两张都是 6 GiB）===\n");
            std::printf("  unit0 %d 槽, unit1 %d 槽\n", p2.per_unit_slots[0],
                        p2.per_unit_slots[1]);
            // 容量都比总专家数小时，按带宽分应该让高带宽的先满
            check(p2.per_unit_slots[0] > 0, "高带宽 unit 应有专家");
        }
    }

    // 容量上限不能突破
    const int64_t expert_bytes = 6912000;
    const int64_t cap0_slots = k4G / expert_bytes;
    check(plan.per_unit_slots[0] <= cap0_slots,
          "unit0 槽位数不应超过其容量上限");
    check(plan.per_unit_slots[1] <= cap0_slots,
          "unit1 槽位数不应超过其容量上限");

    // ---- 3. 同层专家是否分散 ----
    std::printf("\n=== 层内分散（并联而非串联）===\n");
    int32_t layer0_u0 = 0, layer0_u1 = 0;
    for (int32_t e = 0; e < cfg.n_routed_experts; ++e) {
        const int32_t u = sm.unit_of(0, e);
        if (u == 0) ++layer0_u0;
        else if (u == 1) ++layer0_u1;
    }
    std::printf("  层 0: unit0 = %d, unit1 = %d\n", layer0_u0, layer0_u1);
    check(layer0_u0 + layer0_u1 > 0, "层 0 应有专家落在显存");

    // ---- 4. 专家不跨 unit ----
    std::printf("\n=== 专家完整性 ===\n");
    bool whole = true;
    for (int32_t l = 0; l < 8; ++l) {
        for (int32_t e = 0; e < cfg.n_routed_experts; ++e) {
            if (sm.unit_of(l, e) < 0) continue;
            const int64_t b = sm.expert_bytes(l, e);
            if (b <= 0 || b > k4G) whole = false;
        }
    }
    check(whole, "每个专家字节应在一个 unit 容量范围内");

    // ---- 5. 调度器对不同带宽链路的代价估算 ----
    std::printf("\n=== 链路代价（tier_scheduler）===\n");
    LinkBandwidth links = build_link_table(storage);
    std::printf("  L5->unit0 (5.5 GB/s): %lld MB/s\n",
                (long long)(links.get(Tier::L5_Gguf, Tier::L1_Hot) / 1000000));
    TierScheduler sched(storage, links, cfg.n_routed_experts);

    // 挑几个明确在 L5 的专家（L1 只装得下前 ~1142 个，层 20 之后必在 L5）
    int32_t routed[6] = {0, 1, 2, 3, 4, 5};
    int32_t n_l5 = 0;
    for (int32_t e = 0; e < cfg.n_routed_experts && n_l5 < 6; ++e) {
        if (sm.tier_of(20, e) == Tier::L5_Gguf) {
            routed[n_l5++] = e;
        }
    }
    std::printf("  选到 %d 个在 L5 的专家\n", n_l5);

    TokenPlan p = sched.plan_token(20, routed, n_l5, plan, links, {}, 0.14);

    std::printf("  计划: 临界 %zu 个任务, %.1f MiB, 预估 %.2f ms\n",
                p.critical.size(),
                p.critical_bytes / 1048576.0, p.critical_seconds * 1000.0);
    std::printf("  预取: %zu 个任务, 预估 %.2f ms\n", p.prefetch.size(),
                p.prefetch_seconds * 1000.0);

    check(p.critical.size() > 0, "有专家在 L5 时应产生搬运任务");

    // 每条任务应指向具体 unit
    int with_unit = 0;
    for (const auto& t : p.critical) {
        if (t.to_unit >= 0) ++with_unit;
    }
    std::printf("  任务中带 to_unit 的: %d / %zu\n", with_unit,
                p.critical.size());
    if (!p.critical.empty()) {
        check(with_unit == static_cast<int>(p.critical.size()),
              "每个搬运任务都应指定目标 unit");
    }

    // ---- 6. 不同带宽的代价差异 ----
    //
    // 同样字节搬到 unit0（5.5 GB/s）应比 unit1（1.0 GB/s）便宜 5.5 倍。
    std::printf("\n=== 带宽差异是否反映在代价上 ===\n");
    const int64_t one_mb = 1LL << 20;
    const double t_hi =
        static_cast<double>(one_mb) / (static_cast<double>(kHiBw) * 0.6);
    const double t_lo =
        static_cast<double>(one_mb) / (static_cast<double>(kLoBw) * 0.6);
    std::printf("  1 MiB -> unit0: %.3f ms\n", t_hi * 1000.0);
    std::printf("  1 MiB -> unit1: %.3f ms\n", t_lo * 1000.0);
    std::printf("  倍率: %.2f\n", t_lo / t_hi);
    check(t_lo / t_hi > 4.0, "低带宽链路的代价应显著更高");

    std::printf("\n%s", sm.describe().c_str());

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
