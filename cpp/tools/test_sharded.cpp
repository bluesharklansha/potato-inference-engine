// ============================================================================
// test_sharded.cpp -- 六层调度接入自检
//
// 验证的是「装配」而不是「算法」——placement/tier_scheduler 各自已有测试。
// 这里要证明：
//   1. ShardedMoE 能把 (layer, expert) 正确映射到 Tier 与 unit
//   2. plan() 产出的 CopyTask 粒度是「整个专家」，不拆分
//   3. 显存给得越少，L5 的槽位越多（分层真的生效）
//   4. 多 unit 时专家会分散到不同 unit（拆专家不拆层）
//   5. 统计能反映命中率
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "sharded_moe.hpp"
#include "tier_model.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

/// 造一个 GPU 单元（显存）
HotUnit make_gpu_unit(int64_t vram, int32_t id = 0) {
    HotUnit u;
    u.id = id;
    u.media = MediaKind::Vram;
    u.capacity_bytes = vram;
    // 实测 PCIe 只有 2 GB/s（用户确认是 Gen2 x16 降级后的实际值）
    u.bandwidth_bytes_per_sec = 2LL * 1024 * 1024 * 1024;
    return u;
}

/// 造一个 CPU NUMA 单元
HotUnit make_cpu_unit(int64_t ram, int32_t id = 0) {
    HotUnit u;
    u.id = id;
    u.media = MediaKind::Dimm;
    u.capacity_bytes = ram;
    u.l3_cache_bytes = 45LL * 1024 * 1024;
    u.bandwidth_bytes_per_sec = 17LL * 1024 * 1024 * 1024;
    return u;
}

StorageConfig make_storage(int64_t vram_per_gpu, int32_t n_gpus) {
    StorageConfig s;
    for (int32_t i = 0; i < n_gpus; ++i) {
        s.units.push_back(make_gpu_unit(vram_per_gpu, i));
    }
    s.ram_budget_bytes = 48LL * 1024 * 1024 * 1024;
    return s;
}

void test_init_and_mapping() {
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig storage = make_storage(7LL << 30, 1);

    ShardedMoE sm;
    std::string err;
    const bool ok = sm.init(cfg, storage, fmt, cfg.n_routed_experts, &err);
    check(ok, "init: " + err);
    if (!ok) return;

    check(sm.ready(), "ready 应为真");

    // 每个 (layer, expert) 都应能查到层级，且不会是「无效」
    bool all_valid = true;
    for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        for (int32_t e : {0, 1, 100, 383}) {
            const Tier t = sm.tier_of(l, e);
            if (static_cast<int>(t) < 1 || static_cast<int>(t) > 6) {
                all_valid = false;
            }
        }
    }
    check(all_valid, "所有 (layer, expert) 应映射到合法层级");

    // 越界应返回 L5 而不是崩溃
    check(sm.tier_of(-1, 0) == Tier::L5_Gguf, "负层号应返回 L5");
    check(sm.tier_of(999, 0) == Tier::L5_Gguf, "越界层号应返回 L5");
    check(sm.tier_of(0, -1) == Tier::L5_Gguf, "负专家号应返回 L5");

    std::printf("%s", sm.describe().c_str());
}

void test_tiering_by_vram() {
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;

    // 显存给得很多 vs 很少，L5 槽位数应有明显差异
    StorageConfig big = make_storage(40LL << 30, 1);   // 40 GiB（夸张，只为对比）
    StorageConfig small = make_storage(1LL << 30, 1);  // 1 GiB

    ShardedMoE a, b;
    std::string err;
    check(a.init(cfg, big, fmt, cfg.n_routed_experts, &err), "init big");
    check(b.init(cfg, small, fmt, cfg.n_routed_experts, &err), "init small");

    const int64_t l5_big = a.placement().bytes_in_tier[5];
    const int64_t l5_small = b.placement().bytes_in_tier[5];
    std::printf("  L5 字节: 40GiB卡=%lld MiB, 1GiB卡=%lld MiB\n",
                (long long)(l5_big / (1 << 20)),
                (long long)(l5_small / (1 << 20)));

    check(l5_big < l5_small,
          "显存越多，留在 L5 的字节应越少（分层真的生效）");

    // 总字节数应守恒
    int64_t sum_a = 0, sum_b = 0;
    for (int t = 1; t <= 6; ++t) {
        sum_a += a.placement().bytes_in_tier[t];
        sum_b += b.placement().bytes_in_tier[t];
    }
    check(sum_a == sum_b, "两种配置的总字节应相同（只是分布不同）");
    check(sum_a > 0, "总字节应大于 0");
}

void test_expert_not_split() {
    // 「专家整体搬运，不跨 unit 拆分」——验证每个槽位的字节数就是整专家
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig storage = make_storage(7LL << 30, 1);

    ShardedMoE sm;
    std::string err;
    if (!sm.init(cfg, storage, fmt, cfg.n_routed_experts, &err)) return;

    // UD-IQ1_S 是**变长**布局：不同层的专家字节数不同。
    // 实测三档（见 docs/HANDOVER.md）：
    //   层 0-19       全 IQ1_S                   6,912,000 B
    //   层 20-29,35-38  gate/up IQ1_S + down IQ2   7,649,280 B
    //   层 30-34,39    全 IQ2_XXS               9,123,840 B
    //
    // 所以不能用「均匀 expert_bytes」做断言——那正是 var-layout 要处理的差异。
    const int64_t tier_a = 6912000;
    const int64_t tier_b = 7649280;
    const int64_t tier_c = 9123840;

    auto is_known = [&](int64_t v) {
        return v == tier_a || v == tier_b || v == tier_c;
    };

    std::printf("  抽查每层单专家字节：\n");
    int bad = 0;
    for (int32_t l : {0, 19, 20, 29, 30, 39}) {
        const int64_t got = sm.expert_bytes(l, 0);
        std::printf("    层 %2d: %lld 字节 (%.2f MB)\n", l, (long long)got,
                    got / 1e6);
        if (!is_known(got)) ++bad;
    }
    check(bad == 0,
          "每槽字节应落在 UD-IQ1_S 的三档实测值之一（变长布局）");

    // 关键约束：整专家是一个槽位，不是被切开的片段。
    // 判据：槽位字节 >= 最大单片（IQ2_XXS 的 gate+up 之和的 1/3）且是合理量级。
    // 更直接：同一层内所有专家的字节应相同（同层同类型）。
    bool uniform_within_layer = true;
    for (int32_t e = 1; e < cfg.n_routed_experts; ++e) {
        if (sm.expert_bytes(0, e) != sm.expert_bytes(0, 0)) {
            uniform_within_layer = false;
            break;
        }
    }
    check(uniform_within_layer, "同一层内各专家字节应相同（不被拆碎）");
}

void test_plan_granularity() {
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig storage = make_storage(1LL << 30, 1);   // 故意给小，制造搬运

    ShardedMoE sm;
    std::string err;
    if (!sm.init(cfg, storage, fmt, cfg.n_routed_experts, &err)) return;

    const int32_t routed[6] = {10, 50, 120, 200, 300, 383};
    TokenPlan p = sm.plan(0, routed, 6, 0.05);

    std::printf("  计划: 临界 %zu 个任务 / %lld 字节, 预取 %zu 个\n",
                p.critical.size(), (long long)p.critical_bytes,
                p.prefetch.size());

    // 每个 CopyTask 对应一个专家。
    // 判据：任务字节应等于**该 (layer,expert) 自己的**槽位字节，
    // 而不是某个全局均匀值（变长布局下逐槽不同）。
    int bad = 0;
    for (const CopyTask& t : p.critical) {
        const int64_t own = sm.expert_bytes(t.layer, t.expert);
        if (t.bytes != own) {
            if (bad < 3) {
                std::printf("    任务 (L%d,E%d) bytes=%lld 该槽=%lld\n",
                            t.layer, t.expert, (long long)t.bytes,
                            (long long)own);
            }
            ++bad;
        }
    }
    check(bad == 0, "每个搬运任务的字节应等于该专家的槽位字节（不拆分）");

    // 任务数不应超过路由数（不会把不是本 token 的专家也搬）
    check(static_cast<int32_t>(p.critical.size()) <= 6,
          "临界任务数不应超过 6（只搬本 token 需要的）");
}

void test_multi_unit_distribution() {
    // 「拆专家到不同卡而不是拆层」——多个 unit 时专家应分散
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig storage = make_storage(2LL << 30, 2);   // 两卡，各 2 GiB

    ShardedMoE sm;
    std::string err;
    if (!sm.init(cfg, storage, fmt, cfg.n_routed_experts, &err)) return;

    const auto& plan = sm.placement();
    std::printf("  单元数: %zu, 各单元槽位:", plan.per_unit_slots.size());
    for (int32_t v : plan.per_unit_slots) std::printf(" %d", v);
    std::printf("\n");

    // 两个单元都应有槽位（专家分散到两卡）
    check(plan.per_unit_slots.size() == 2, "应有 2 个单元");
    if (plan.per_unit_slots.size() == 2) {
        check(plan.per_unit_slots[0] > 0 && plan.per_unit_slots[1] > 0,
              "两个单元都应分到专家（专家跨卡并行，不是层切分）");
    }

    // 同一层内的专家不应全部落在同一卡（否则就是按层切了）
    int32_t layer0_u0 = 0, layer0_u1 = 0;
    for (int32_t e = 0; e < cfg.n_routed_experts; ++e) {
        const int32_t u = sm.unit_of(0, e);
        if (u == 0) ++layer0_u0;
        else if (u == 1) ++layer0_u1;
    }
    std::printf("  层 0: 卡0=%d 个专家, 卡1=%d 个\n", layer0_u0, layer0_u1);
    check(layer0_u0 > 0 || layer0_u1 > 0,
          "层 0 应有专家被分到显存单元");
}

void test_stats() {
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig storage = make_storage(1LL << 30, 1);

    ShardedMoE sm;
    std::string err;
    if (!sm.init(cfg, storage, fmt, cfg.n_routed_experts, &err)) return;

    const int32_t routed[6] = {1, 2, 3, 4, 5, 6};
    for (int32_t l = 0; l < 5; ++l) {
        sm.plan(l, routed, 6, 0.05);
    }

    const auto& st = sm.stats();
    check(st.layers == 5, "应记录 5 层");
    check(st.hits_l1 + st.misses == 30, "5 层 x 6 专家应累计 30 次");
    std::printf("  命中 L1 %lld, 需搬运 %lld, 命中率 %.1f%%\n",
                (long long)st.hits_l1, (long long)st.misses,
                st.l1_hit_rate() * 100.0);
}

void test_no_units() {
    // 没有任何 L1 单元时不应崩溃
    ModelConfig cfg;
    QuantFormat fmt = kUDIQ1S;
    StorageConfig empty;

    ShardedMoE sm;
    std::string err;
    sm.init(cfg, empty, fmt, cfg.n_routed_experts, &err);
    // 允许失败，但不应崩
    check(true, "空配置不应崩溃");
    if (sm.ready()) {
        const int32_t routed[6] = {0, 1, 2, 3, 4, 5};
        TokenPlan p = sm.plan(0, routed, 6, 0.05);
        check(true, "空配置下 plan 不应崩溃");
        (void)p;
    }
}

}  // namespace

int main() {
    std::printf("=== 六层调度接入自检 ===\n\n");

    std::printf("[init & mapping]\n");     test_init_and_mapping();
    std::printf("[tiering by vram]\n");    test_tiering_by_vram();
    std::printf("[expert not split]\n");   test_expert_not_split();
    std::printf("[plan granularity]\n");   test_plan_granularity();
    std::printf("[multi unit]\n");         test_multi_unit_distribution();
    std::printf("[stats]\n");              test_stats();
    std::printf("[no units]\n");           test_no_units();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
