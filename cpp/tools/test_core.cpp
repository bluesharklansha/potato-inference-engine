// ============================================================================
// test_core.cpp —— 纯 CPU 核心的自检
//
// 在编译器就绪后运行：
//   cmake --build build --config Release
//   build\Release\dsv41_test.exe
//
// 覆盖点：
//   1. largest_remainder 的求和守恒（含权重全零、极小权重）
//   2. 放置的容量约束（不超各单元物理容量、不超总槽位）
//   3. GPU 优先：优先级策略下显存必须先填满
//   4. 预取预算：不超过链路带宽比例与硬上限
//   5. 预取自适应：命中率低时门限上调
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "expert_layout.hpp"
#include "placement.hpp"
#include "spec_prefetch.hpp"
#include "tier_model.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}


HotUnit make_gpu(int id, int64_t bytes, int64_t bw, int numa) {
    HotUnit u;
    u.id = id;
    u.media = MediaKind::Vram;
    u.capacity_bytes = bytes;
    u.bandwidth_bytes_per_sec = bw;
    u.numa_node = numa;
    return u;
}

HotUnit make_numa(int id, int64_t bytes, int64_t bw, int64_t l3, int numa) {
    HotUnit u;
    u.id = id;
    u.media = MediaKind::Dimm;
    u.capacity_bytes = bytes;
    u.bandwidth_bytes_per_sec = bw;
    u.numa_node = numa;
    u.l3_cache_bytes = l3;
    u.l2_cache_bytes = 4 * 1024 * 1024;
    u.l1_cache_bytes = 1024 * 1024;
    return u;
}

// ---- 1. 放置的通用不变量 ----
//
// 注意：容量约束必须按**字节**判定，不能按槽位个数。
// 变长布局下每槽字节不同，用「槽位数 ≤ 容量/单槽字节」会算错。
void test_placement_invariants(const char* name, StorageConfig s) {
    const int64_t total_slots = kCfg.total_expert_slots();

    PlacementPlan p = plan_placement(kCfg, s, kUDIQ1S);

    // 槽位总数必须精确等于模型槽位数
    int64_t n_all = 0;
    for (int t = 1; t <= 6; ++t) n_all += p.slots_in_tier[t];
    check(n_all == total_slots,
          std::string(name) + ": 槽位总数 " + std::to_string(n_all) +
              " != " + std::to_string(total_slots));

    // 各单元不得超出物理容量（按字节）
    for (size_t i = 0; i < s.units.size(); ++i) {
        double cap = static_cast<double>(s.units[i].capacity_bytes);
        if (s.units[i].is_gpu()) cap *= s.vram_weight_fraction;
        check(static_cast<double>(p.per_unit_bytes[i]) <= cap + 1.0,
              std::string(name) + ": unit" + std::to_string(i) +
                  " 字节超容量 " + std::to_string(p.per_unit_bytes[i]) +
                  " > " + std::to_string(static_cast<int64_t>(cap)));
        check(p.per_unit_slots[i] >= 0,
              std::string(name) + ": unit" + std::to_string(i) + " 负槽位");
    }

    // L2 不得重复计算 NUMA 单元已占用的内存
    int64_t numa_used = 0;
    for (size_t i = 0; i < s.units.size(); ++i) {
        if (!s.units[i].is_gpu()) numa_used += p.per_unit_bytes[i];
    }
    const int64_t unit_bytes =
        p.uniform_layout ? kUDIQ1S.expert_bytes(kCfg) : 1;
    check(numa_used + p.bytes_in_tier[2] <= s.ram_budget_bytes + unit_bytes,
          std::string(name) + ": L2 与 NUMA 单元重复计算内存");

    // 目标专家总数不变：L1 各单元槽位数求和 = 第 1 层的总槽位数
    int64_t unit_slot_sum = 0;
    for (int32_t v : p.per_unit_slots) unit_slot_sum += v;
    check(unit_slot_sum == p.slots_in_tier[1],
          std::string(name) + ": 单元槽位和不等于 L1 槽位数");

    // 优先级策略下：只要 L1 未满，GPU 单元必须已填满
    if (s.split_policy == SplitPolicy::Priority) {
        const bool l1_full = p.slots_in_tier[1] >= total_slots;
        if (!l1_full) {
            for (size_t i = 0; i < s.units.size(); ++i) {
                if (!s.units[i].is_gpu()) continue;
                double cap = static_cast<double>(s.units[i].capacity_bytes) *
                             s.vram_weight_fraction;
                // 已填到容量 99% 以上即视为填满（留出除不尽余量）
                check(static_cast<double>(p.per_unit_bytes[i]) >= cap * 0.99,
                      std::string(name) + ": GPU" + std::to_string(i) +
                          " 未填满但 L1 未满（" +
                          std::to_string(p.per_unit_bytes[i]) + "/" +
                          std::to_string(static_cast<int64_t>(cap)) + "）");
            }
        }
    }
}

void test_placement_cases() {
    const int64_t G = 1LL << 30;

    // 本机形态：2 卡 + 双路，容量不足
    {
        StorageConfig s;
        s.units = {
            make_gpu(0, 8 * G, int64_t(2 * G), 0),
            make_gpu(1, 8 * G, int64_t(2 * G), 1),
            make_numa(2, 20 * G, int64_t(17 * G), 45LL << 20, 0),
            make_numa(3, 20 * G, int64_t(17 * G), 45LL << 20, 1),
        };
        s.ram_budget_bytes = 40 * G;
        s.numa_nodes = 2;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("本机", s);
    }

    // 大三缓：容量充足
    {
        StorageConfig s;
        s.units = {
            make_gpu(0, 24 * G, int64_t(16 * G), 0),
            make_gpu(1, 24 * G, int64_t(16 * G), 1),
            make_numa(2, 64 * G, int64_t(50 * G), 768LL << 20, 0),
            make_numa(3, 64 * G, int64_t(50 * G), 768LL << 20, 1),
        };
        s.ram_budget_bytes = 128 * G;
        s.numa_nodes = 2;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("大三缓", s);
    }

    // 仅 GPU，无 CPU 帮扶
    {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, int64_t(2 * G), 0),
                   make_gpu(1, 8 * G, int64_t(2 * G), 1)};
        s.ram_budget_bytes = 0;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("仅GPU", s);
    }

    // 单卡单 NUMA
    {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, int64_t(2 * G), 0),
                   make_numa(1, 20 * G, int64_t(17 * G), 45LL << 20, 0)};
        s.ram_budget_bytes = 20 * G;
        s.numa_nodes = 1;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("单卡单NUMA", s);
    }

    // 均分策略
    {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, int64_t(2 * G), 0),
                   make_gpu(1, 8 * G, int64_t(2 * G), 1),
                   make_numa(2, 20 * G, int64_t(17 * G), 45LL << 20, 0),
                   make_numa(3, 20 * G, int64_t(17 * G), 45LL << 20, 1)};
        s.ram_budget_bytes = 40 * G;
        s.numa_nodes = 2;
        s.split_policy = SplitPolicy::Uniform;
        test_placement_invariants("均分", s);
    }

    // 零带宽：不得崩溃，不得除零
    {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, 0, 0),
                   make_numa(1, 20 * G, 0, 45LL << 20, 0)};
        s.ram_budget_bytes = 20 * G;
        s.numa_nodes = 1;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("零带宽", s);
    }

    // 无单元
    {
        StorageConfig s;
        s.ram_budget_bytes = 40 * G;
        test_placement_invariants("无单元", s);
    }

    // 带 L3 傲腾与 L4 缓存
    {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, int64_t(2 * G), 0)};
        s.ram_budget_bytes = 20 * G;
        s.optane.tier = Tier::L3_Optane;
        s.optane.media = MediaKind::Optane;
        s.optane.capacity_bytes = 30 * G;
        s.ssd_cache.tier = Tier::L4_SsdCache;
        s.ssd_cache.media = MediaKind::Nvme;
        s.ssd_cache.capacity_bytes = 50 * G;
        s.split_policy = SplitPolicy::Priority;
        test_placement_invariants("L3+L4", s);
    }
}

// ---- 2. 预取预算 ----
void test_prefetch_budget() {
    const int64_t G = 1LL << 30;
    const int64_t eb = kUDIQ1S.expert_bytes(kCfg);

    // 构造一个**偏斜**的转移表：p 的主要后继是 p+1（权重 6/9），
    // 其余 p+2..p+4 各 1/9。这比均等后继更接近真实 MoE 路由的长尾分布。
    TransitionTable hist;
    for (int32_t p = 0; p < 384; ++p) {
        const int32_t main_next = (p + 1) % 384;
        for (int32_t r = 0; r < 6; ++r)
            hist.observe(0, &p, 1, &main_next, 1);
        for (int32_t d = 2; d <= 4; ++d) {
            const int32_t n = (p + d) % 384;
            hist.observe(0, &p, 1, &n, 1);
        }
    }

    std::vector<int32_t> prev = {0, 1, 2, 3, 4, 5};

    // 低带宽：预算极小，候选必须被截断
    {
        PrefetchConfig cfg;
        cfg.bandwidth_budget = 0.6f;
        cfg.max_prefetch_bytes_per_step = 64LL << 20;
        SpeculativePrefetcher pf(cfg);
        auto c = pf.plan(hist, 0, prev, eb, int64_t(2 * G), 0.02);
        const int64_t bytes =
            static_cast<int64_t>(c.size()) * eb;
        const double usable = double(2 * G) * 0.6 * 0.02;
        check(bytes <= int64_t(usable) + eb,
              "预算超限：低带宽下预取字节超链路比例预算");
        check(c.size() <= cfg.max_candidates_per_layer,
              "预算超限：候选数超过 max_candidates_per_layer");
    }

    // 高带宽：不得超出候选数上限
    {
        SpeculativePrefetcher pf;
        auto c = pf.plan(hist, 0, prev, eb, int64_t(64 * G), 0.2);
        check(static_cast<int32_t>(c.size()) <= 8,
              "高带宽下候选数超过上限 8");
        check(!c.empty(), "高带宽下未产出任何候选");
    }

    // 置信度降序
    {
        SpeculativePrefetcher pf;
        auto c = pf.plan(hist, 0, prev, eb, int64_t(64 * G), 0.2);
        bool sorted = true;
        for (size_t i = 1; i < c.size(); ++i)
            if (c[i - 1].confidence < c[i].confidence) sorted = false;
        check(sorted, "候选未按置信度降序");
    }

    // 零预算不得产出候选
    {
        SpeculativePrefetcher pf;
        auto c = pf.plan(hist, 0, prev, eb, 0, 0.0);
        check(c.empty(), "零带宽仍产出候选");
    }

    // 门限必须真的滤掉低概率后继：
    // 主后继 6/9≈0.667 应保留，次后继 1/9≈0.111 应被滤掉（默认门限 0.15）。
    {
        SpeculativePrefetcher pf;
        auto c = pf.plan(hist, 0, prev, eb, int64_t(64 * G), 0.2);
        bool all_above = true;
        for (auto& x : c)
            if (x.confidence < pf.confidence_threshold()) all_above = false;
        check(all_above, "候选置信度低于门限却仍被返回");
        // 每个 prev 只应保留 1 个主后继，6 个 prev → 至多 6 个候选
        check(static_cast<int32_t>(c.size()) <= 6,
              "门限未滤掉次后继：候选数 " + std::to_string(c.size()) + " > 6");
    }
}

// ---- 3. 预取自适应 ----
void test_prefetch_adaptive() {
    // 命中率低 → 门限上调
    {
        SpeculativePrefetcher pf;
        const float t0 = pf.confidence_threshold();
        for (int i = 0; i < 40; ++i) pf.feedback(100, 0, 0, 100 * 8000000);
        check(pf.confidence_threshold() > t0, "低命中率未上调门限");
    }
    // 命中率高 → 门限下调
    {
        SpeculativePrefetcher pf;
        const float t0 = pf.confidence_threshold();
        for (int i = 0; i < 40; ++i) pf.feedback(100, 100, 100 * 8000000, 0);
        check(pf.confidence_threshold() < t0, "高命中率未下调门限");
    }
    // 门限不得越界
    {
        SpeculativePrefetcher pf;
        for (int i = 0; i < 500; ++i) pf.feedback(100, 0, 0, 0);
        check(pf.confidence_threshold() <= 0.60f + 1e-6f,
              "门限越过上限");
    }
    {
        SpeculativePrefetcher pf;
        for (int i = 0; i < 500; ++i) pf.feedback(100, 100, 0, 0);
        check(pf.confidence_threshold() >= 0.02f - 1e-6f,
              "门限越过下限");
    }
}

// ---- 4. KV 策略 ----
void test_kv() {
    auto presets = builtin_kv_presets();
    check(!presets.empty(), "KV 预设为空");
    for (auto& p : presets) {
        check(!p.segments.empty(), "KV 预设 " + p.name + " 无分段");
        // 分段必须按比例升序
        for (size_t i = 1; i < p.segments.size(); ++i) {
            check(p.segments[i - 1].upper_ratio <= p.segments[i].upper_ratio,
                  "KV 预设 " + p.name + " 分段未升序");
        }
        // bits_for 边界
        auto [k0, v0] = p.bits_for(0.0);
        auto [k1, v1] = p.bits_for(1.0);
        check(k0 >= 1 && k0 <= 16, "KV 预设 " + p.name + " K 位宽越界");
        check(v0 >= 1 && v0 <= 16, "KV 预设 " + p.name + " V 位宽越界");
        check(k1 >= 1 && k1 <= 16, "KV 预设 " + p.name + " K 位宽越界(远端)");
        check(v1 >= 1 && v1 <= 16, "KV 预设 " + p.name + " V 位宽越界(远端)");
        (void)k1; (void)v1;
    }
    // 近端精度应不低于远端
    for (auto& p : presets) {
        auto near_ = p.bits_for(0.01);
        auto far_ = p.bits_for(1.0);
        check(near_.first >= far_.first,
              "KV 预设 " + p.name + " 近端 K 精度低于远端");
    }
}

// ---- 5. 布局与变长放置 ----
void test_layout() {
    // UD-IQ1_S —— 名字像定长，实际是变长。
    // 实测：blk.0-19 全 IQ1_S(6.912MB)，blk.20-29 gate/up=IQ1_S+down=IQ2_XXS
    //       (7.649MB)，blk.30-34 全 IQ2_XXS(9.124MB)，blk.35-38 混合(7.649MB)，
    //       blk.39 全 IQ2_XXS(9.124MB)。
    {
        auto lay = make_layout(kCfg, kUDIQ1S);
        check(!lay->is_uniform(),
              "UD-IQ1_S 实际是变长布局（UD 在同层内也换类型）");

        const int64_t b0  = lay->bytes_of(0, 0);    // 全 IQ1_S
        const int64_t b20 = lay->bytes_of(20, 0);   // down 换 IQ2_XXS
        const int64_t b30 = lay->bytes_of(30, 0);   // 全 IQ2_XXS
        check(b0 == 6912000,
              "blk.0 单专家应为 6,912,000，实际 " + std::to_string(b0));
        check(b20 == 7649280,
              "blk.20 单专家应为 7,649,280，实际 " + std::to_string(b20));
        check(b30 == 9123840,
              "blk.30 单专家应为 9,123,840，实际 " + std::to_string(b30));
        check(b0 < b20 && b20 < b30, "三种组合的尺寸应递增");

        // 层内各专家同尺寸
        check(lay->bytes_of(0, 0) == lay->bytes_of(0, 383),
              "同层内各专家应同尺寸");

        // 关键对账：40 层专家总量必须等于加载器统计的
        // IQ1_S(72.51) + IQ2_XXS(34.80) = 107.31 GiB
        int64_t total = 0;
        for (int32_t l = 0; l < kCfg.num_hidden_layers; ++l)
            total += lay->bytes_of(l, 0) * kCfg.n_routed_experts;
        const double gib = static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0);
        check(gib > 107.0 && gib < 107.6,
              "40 层专家总量应约 107.31 GiB，实际 " +
                  std::to_string(gib));
    }

    // UD-IQ3_XXS 必须是变长，且层间确实不同
    {
        auto lay = make_layout(kCfg, kUDIQ3XXS);
        check(!lay->is_uniform(), "UD-IQ3_XXS 应为变长布局");
        check(lay->uniform_bytes() < 0, "变长布局不应有统一字节");
        const int64_t b0 = lay->bytes_of(0, 0);   // IQ2_XS 层
        const int64_t b2 = lay->bytes_of(2, 0);   // IQ2_XXS 层
        check(b0 != b2, "UD-IQ3_XXS 的 blk.0 与 blk.2 应不同");
        check(b0 > b2, "IQ2_XS 层应大于 IQ2_XXS 层");
        // 实测：blk.0-1 = 5025.30 MB/层 -> 13.0867 MB/专家
        //       blk.2+  = 4742.18 MB/层 -> 12.3494 MB/专家
        check(b0 > 13000000 && b0 < 13200000,
              "UD-IQ3_XXS blk.0 单专家字节偏离实测：" + std::to_string(b0));
        check(b2 > 12200000 && b2 < 12500000,
              "UD-IQ3_XXS blk.2 单专家字节偏离实测：" + std::to_string(b2));
        // 层内同尺寸（同一三维张量的切片）
        check(lay->bytes_of(0, 0) == lay->bytes_of(0, 383),
              "同层内各专家应同尺寸");
    }

    // 空层的处理：没专家的层返回 0，放置不得崩
    {
        auto lay = make_layout(kCfg, kUDIQ3XXS);
        check(lay->bytes_of(999, 0) == 0, "越界层应返回 0 而非崩溃");
        check(lay->bytes_of(-1, 0) == 0, "负层号应返回 0 而非崩溃");
    }
}

void test_variable_placement() {
    const int64_t G = 1LL << 30;

    auto make_cfg = [&](SplitPolicy pol) {
        StorageConfig s;
        s.units = {make_gpu(0, 8 * G, int64_t(2 * G), 0),
                   make_gpu(1, 8 * G, int64_t(2 * G), 1),
                   make_numa(2, 20 * G, int64_t(17 * G), 45LL << 20, 0),
                   make_numa(3, 20 * G, int64_t(17 * G), 45LL << 20, 1)};
        s.ram_budget_bytes = 40 * G;
        s.numa_nodes = 2;
        s.split_policy = pol;
        return s;
    };

    auto layout = make_layout(kCfg, kUDIQ3XXS);

    for (auto pol : {SplitPolicy::Priority, SplitPolicy::Uniform}) {
        const char* name = (pol == SplitPolicy::Priority) ? "变长/优先" : "变长/均分";
        StorageConfig s = make_cfg(pol);
        PlacementPlan p = plan_placement(kCfg, s, *layout, false);

        // 槽位总数守恒
        int64_t n = 0;
        for (int t = 1; t <= 6; ++t) n += p.slots_in_tier[t];
        check(n == kCfg.total_expert_slots(),
              std::string(name) + ": 槽位总数不守恒 " + std::to_string(n));

        // 每单元字节不得超容量
        for (size_t i = 0; i < s.units.size(); ++i) {
            double cap = static_cast<double>(s.units[i].capacity_bytes);
            if (s.units[i].is_gpu()) cap *= s.vram_weight_fraction;
            check(static_cast<double>(p.per_unit_bytes[i]) <= cap + 1.0,
                  std::string(name) + ": unit" + std::to_string(i) +
                      " 字节超容量");
        }

        // 槽位字节必须逐个来自布局，不得是常数
        bool bytes_ok = true;
        for (const auto& sl : p.slots) {
            if (sl.bytes != layout->bytes_of(sl.layer, sl.expert))
                bytes_ok = false;
        }
        check(bytes_ok, std::string(name) + ": 槽位字节未按布局逐槽填写");

        // 优先级下 GPU 必须先填满
        if (pol == SplitPolicy::Priority) {
            const bool l1_full = p.slots_in_tier[1] >= kCfg.total_expert_slots();
            if (!l1_full) {
                bool any_empty_gpu = false;
                for (size_t i = 0; i < s.units.size(); ++i) {
                    if (s.units[i].is_gpu() && p.per_unit_bytes[i] == 0)
                        any_empty_gpu = true;
                }
                check(!any_empty_gpu,
                      std::string(name) + ": 显存未填却有空单元");
            }
        }
    }

    // 同一配置下，L1 都被容量封顶，所以字节数应接近；
    // 但 IQ3_XXS 每槽更重，槽位数必须明显更少。
    {
        StorageConfig s = make_cfg(SplitPolicy::Priority);
        auto u1 = make_layout(kCfg, kUDIQ1S);
        auto p1 = plan_placement(kCfg, s, *u1, true);
        auto p3 = plan_placement(kCfg, s, *layout, false);

        check(p3.slots_in_tier[1] < p1.slots_in_tier[1],
              "IQ3_XXS 的 L1 槽位数应少于 IQ1_S（每槽更重）");

        // 字节数应接近：都被同一批单元容量封顶，差异只来自整除余量
        const double r = static_cast<double>(p3.bytes_in_tier[1]) /
                         static_cast<double>(p1.bytes_in_tier[1]);
        check(r > 0.80 && r < 1.20,
              "两种格式的 L1 字节应接近容量上限，实际比值 " +
                  std::to_string(r));
    }
}

}  // namespace

int main() {
    std::printf("=== DSV41 core self-test ===\n\n");

    std::printf("[placement]\n");
    test_placement_cases();

    std::printf("[prefetch budget]\n");
    test_prefetch_budget();

    std::printf("[prefetch adaptive]\n");
    test_prefetch_adaptive();

    std::printf("[kv policy]\n");
    test_kv();

    std::printf("[layout]\n");
    test_layout();

    std::printf("[variable placement]\n");
    test_variable_placement();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
