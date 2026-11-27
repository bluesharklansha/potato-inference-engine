// ============================================================================
// test_scheduler.cpp —— 分层搬运调度自检
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "tier_scheduler.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

constexpr int64_t kGiB = 1LL << 30;

/// 本机形态：2 卡 Gen1 x8（2 GiB/s）+ 双路 DDR3（17 GiB/s）
StorageConfig make_local_storage() {
    StorageConfig s;
    HotUnit g0;
    g0.id = 0; g0.media = MediaKind::Vram;
    g0.capacity_bytes = 8 * kGiB;
    g0.bandwidth_bytes_per_sec = 2 * kGiB;
    g0.numa_node = 0;

    HotUnit g1 = g0;
    g1.id = 1; g1.numa_node = 1;

    HotUnit n0;
    n0.id = 2; n0.media = MediaKind::Dimm;
    n0.capacity_bytes = 20 * kGiB;
    n0.bandwidth_bytes_per_sec = 17 * kGiB;
    n0.numa_node = 0;

    HotUnit n1 = n0;
    n1.id = 3; n1.numa_node = 1;

    s.units = {g0, g1, n0, n1};
    s.ram_budget_bytes = 40 * kGiB;
    s.split_policy = SplitPolicy::Priority;
    return s;
}

/// 造一个简单的放置方案：前 N 个槽进 L1，其余进 L5
PlacementPlan make_plan(int64_t l1_slots, int64_t expert_bytes) {
    PlacementPlan p;
    const int64_t total = 40 * 384;
    p.slots.reserve(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i) {
        ExpertSlot s;
        s.layer = static_cast<int32_t>(i / 384);
        s.expert = static_cast<int32_t>(i % 384);
        s.bytes = expert_bytes;
        s.tier = (i < l1_slots) ? Tier::L1_Hot : Tier::L5_Gguf;
        s.unit = (i < l1_slots) ? 0 : -1;
        p.slots.push_back(s);
    }
    p.uniform_layout = true;
    return p;
}

void test_link_table() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);

    // L5 -> L1 应取最慢的 GPU 链路（2 GiB/s），而不是 DDR3 的 17
    const int64_t l5_l1 = links.get(Tier::L5_Gguf, Tier::L1_Hot);
    check(l5_l1 == 2 * kGiB,
          "L5->L1 应取最慢 GPU 链路的 2 GiB/s，实际 " +
              std::to_string(static_cast<double>(l5_l1) / kGiB) + " GiB/s");

    // L6 -> L1 同理
    check(links.get(Tier::L6_Network, Tier::L1_Hot) == 2 * kGiB,
          "L6->L1 应为 2 GiB/s");

    // L1 -> L1 应给大带宽（无需搬运）
    check(links.get(Tier::L1_Hot, Tier::L1_Hot) >= 100 * kGiB,
          "L1->L1 应是大带宽");

    // L5 -> L2 应取两者较慢
    const int64_t l5_l2 = links.get(Tier::L5_Gguf, Tier::L2_Ram);
    check(l5_l2 > 0 && l5_l2 <= 2 * kGiB,
          "L5->L2 应不超过 2 GiB/s，实际 " +
              std::to_string(static_cast<double>(l5_l2) / kGiB));
}

void test_no_copy_when_in_l1() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);

    // 全部 384 槽都在 L1
    PlacementPlan p = make_plan(384, 6912000);
    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};

    TokenPlan plan = sch.plan_token(0, routed, 6, p, links, {}, 0.05);
    check(plan.critical.empty(), "专家已在 L1 时不应有临界搬运");
    check(plan.critical_bytes == 0, "临界字节应为 0");
    check(plan.critical_seconds == 0.0, "临界耗时应为 0");
}

void test_all_from_disk() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);

    // 全部在 L5
    PlacementPlan p = make_plan(0, 6912000);
    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};
    const int64_t per = 6912000;

    TokenPlan plan = sch.plan_token(0, routed, 6, p, links, {}, 0.05);
    check(static_cast<int>(plan.critical.size()) == 6,
          "应有 6 个临界搬运，实际 " + std::to_string(plan.critical.size()));
    check(plan.critical_bytes == 6 * per,
          "临界字节应为 6 * 6912000");
    check(plan.prefetch.empty(), "无投机候选时不应有预取");

    // 耗时 = 6 * per / (2 GiB/s)
    const double expect = static_cast<double>(6 * per) / (2.0 * kGiB);
    check(std::fabs(plan.critical_seconds - expect) < 1e-9,
          "临界耗时应为 " + std::to_string(expect) + " 秒，实际 " +
              std::to_string(plan.critical_seconds));
}

void test_prefetch_budget() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);

    PlacementPlan p = make_plan(0, 6912000);
    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};

    // 大量候选：24 个（每层上限 8，但这里直接给 24）
    std::vector<PrefetchCandidate> spec;
    for (int i = 0; i < 24; ++i) {
        PrefetchCandidate c;
        c.layer = 0;
        c.expert = 100 + i;
        c.confidence = 0.5f;
        c.bytes = 6912000;
        spec.push_back(c);
    }

    // 短窗口：预算很小，应发生裁剪
    TokenPlan p1 = sch.plan_token(0, routed, 6, p, links, spec, 0.01);
    check(p1.prefetch_throttled, "短窗口下预取应被裁剪");
    // 预算 = 2 GiB/s * 0.6 * 0.01s = 12.88 MB，约 1.86 个专家
    const double budget_mb = (2.0 * kGiB) * 0.6 * 0.01 / 1e6;
    check(static_cast<double>(p1.prefetch_bytes) / 1e6 <= budget_mb + 7.0,
          "预取字节应受预算约束，预算 " + std::to_string(budget_mb) +
              " MB，实际 " + std::to_string(p1.prefetch_bytes / 1e6) + " MB");

    // 长窗口：预算充足，应全取
    TierScheduler sch2(s, links);
    TokenPlan p2 = sch2.plan_token(0, routed, 6, p, links, spec, 1.0);
    check(!p2.prefetch_throttled, "长窗口下不应裁剪");
    check(static_cast<int>(p2.prefetch.size()) == 24,
          "长窗口下应取全部 24 个候选，实际 " +
              std::to_string(p2.prefetch.size()));
}

void test_budget_ratio() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);

    PlacementPlan p = make_plan(0, 6912000);
    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};
    std::vector<PrefetchCandidate> spec;
    for (int i = 0; i < 8; ++i) {
        PrefetchCandidate c;
        c.layer = 0; c.expert = 200 + i; c.confidence = 0.5f; c.bytes = 6912000;
        spec.push_back(c);
    }

    // ratio=0.2 应比 ratio=0.8 取得少
    TierScheduler s1(s, links), s2(s, links);
    TokenPlan a = s1.plan_token(0, routed, 6, p, links, spec, 0.1, 0.2f);
    TokenPlan b = s2.plan_token(0, routed, 6, p, links, spec, 0.1, 0.8f);
    check(a.prefetch_bytes < b.prefetch_bytes,
          "ratio=0.2 的预取量应小于 ratio=0.8，实际 " +
              std::to_string(a.prefetch_bytes) + " vs " +
              std::to_string(b.prefetch_bytes));
}

void test_layer_indexing() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);

    // 只让 layer 39 的前 384 槽在 L1（即整层 39 在 L1）
    PlacementPlan p;
    const int64_t total = 40 * 384;
    for (int64_t i = 0; i < total; ++i) {
        ExpertSlot sl;
        sl.layer = static_cast<int32_t>(i / 384);
        sl.expert = static_cast<int32_t>(i % 384);
        sl.bytes = 6912000;
        const bool in_l1 = (i >= 39LL * 384);
        sl.tier = in_l1 ? Tier::L1_Hot : Tier::L5_Gguf;
        p.slots.push_back(sl);
    }
    p.uniform_layout = true;

    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};

    // layer 39 的专家应在 L1，无搬运
    TokenPlan pl39 = sch.plan_token(39, routed, 6, p, links, {}, 0.05);
    check(pl39.critical.empty(), "layer 39 的专家在 L1，不应搬运");

    // layer 0 的专家在 L5，需要搬运
    TokenPlan pl0 = sch.plan_token(0, routed, 6, p, links, {}, 0.05);
    check(static_cast<int>(pl0.critical.size()) == 6,
          "layer 0 的专家应需要 6 次搬运");
}

void test_out_of_range() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);
    PlacementPlan p = make_plan(384, 6912000);

    // 越界的专家编号不应崩溃
    const int32_t routed[6] = {0, 99999, -1, 2, 3, 4};
    TokenPlan plan = sch.plan_token(0, routed, 6, p, links, {}, 0.05);
    // 只有 0/2/3/4 有效且都在 L1 -> 无搬运
    check(plan.critical.empty(), "越界专家应被跳过而不是崩溃");

    // 越界的层号
    const int32_t ok[6] = {0, 1, 2, 3, 4, 5};
    TokenPlan plan2 = sch.plan_token(9999, ok, 6, p, links, {}, 0.05);
    check(plan2.critical.empty(), "越界层号应返回空计划而不是崩溃");
}

void test_stats() {
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);
    PlacementPlan p = make_plan(0, 6912000);
    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};

    for (int i = 0; i < 10; ++i) {
        sch.plan_token(0, routed, 6, p, links, {}, 0.05);
    }
    check(sch.stats().tokens == 10, "应累计 10 个 token");
    check(sch.stats().critical_bytes == 10 * 6 * 6912000,
          "临界字节应累计");
}

void test_estimate_parallel_links() {
    // 不同链路可并行，所以估算取最大值而非求和
    StorageConfig s = make_local_storage();
    LinkBandwidth links = build_link_table(s);
    TierScheduler sch(s, links);

    PlacementPlan p;
    p.slots.resize(384 * 40);
    for (auto& sl : p.slots) { sl.bytes = 6912000; sl.tier = Tier::L5_Gguf; }

    const int32_t routed[6] = {0, 1, 2, 3, 4, 5};
    TokenPlan plan = sch.plan_token(0, routed, 6, p, links, {}, 0.05);

    // 6 个任务全在 L5->L1 同一条链路，应串行累加
    const double expect = 6.0 * 6912000.0 / (2.0 * kGiB);
    check(std::fabs(plan.critical_seconds - expect) < 1e-9,
          "同链路应串行累加");
}

}  // namespace

int main() {
    std::printf("=== 分层搬运调度自检 ===\n\n");

    std::printf("[link table]\n");          test_link_table();
    std::printf("[no copy in L1]\n");       test_no_copy_when_in_l1();
    std::printf("[all from disk]\n");       test_all_from_disk();
    std::printf("[prefetch budget]\n");     test_prefetch_budget();
    std::printf("[budget ratio]\n");        test_budget_ratio();
    std::printf("[layer indexing]\n");      test_layer_indexing();
    std::printf("[out of range]\n");        test_out_of_range();
    std::printf("[stats]\n");               test_stats();
    std::printf("[parallel links]\n");      test_estimate_parallel_links();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
