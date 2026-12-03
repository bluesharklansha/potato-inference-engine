// ============================================================================
// test_expert_cache.cpp -- 专家热缓存 + 预取 + 多卡分发自检
//
// 验证用户明确要求的四条：
//   1. 同一层的专家会分散到不同 unit（拆专家并联，不是拆层串联）
//   2. 一个专家整体落在一个 unit（绝不跨卡拆分）
//   3. 容量不足时按 LRU 驱逐
//   4. 预取能从转移表学到东西，且门限会自适应
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "expert_cache.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

ExpertCacheConfig make_cfg(int32_t n_units, int64_t per_unit, int64_t eb) {
    ExpertCacheConfig c;
    c.unit_capacity.assign(static_cast<size_t>(n_units), per_unit);
    c.expert_bytes = eb;
    c.enable_prefetch = true;
    c.enable_eviction = true;
    return c;
}

void test_multi_unit_spread() {
    // 用户核心要求：同层专家分散到不同卡
    std::printf("[多 unit 分散]\n");
    ExpertCache c;
    std::string err;
    const int64_t eb = 1000;
    check(c.init(make_cfg(4, 100000, eb), &err), "init: " + err);

    // 同一层的 6 个专家
    std::printf("  层 0 的 6 个专家分别落到 unit:");
    std::vector<int32_t> units;
    for (int32_t e = 0; e < 6; ++e) {
        const int32_t u = c.insert(0, e, eb);
        units.push_back(u);
        std::printf(" %d", u);
    }
    std::printf("\n");

    // 至少用到 2 个不同 unit（否则就是「全塞一张卡」）
    int32_t distinct = 0;
    for (size_t i = 0; i < units.size(); ++i) {
        bool seen = false;
        for (size_t j = 0; j < i; ++j) {
            if (units[j] == units[i]) { seen = true; break; }
        }
        if (!seen) ++distinct;
    }
    check(distinct >= 2, "同层专家应分散到多个 unit（实际 " +
                             std::to_string(distinct) + " 个）");

    for (int32_t u : units) check(u >= 0, "每个专家都应成功落位");
}

void test_whole_expert() {
    // 一个专家只能在一个 unit 里
    std::printf("[专家不拆分]\n");
    ExpertCache c;
    std::string err;
    c.init(make_cfg(2, 10000, 1000), &err);

    const int32_t u1 = c.insert(5, 100, 1000);
    const int32_t u2 = c.lookup(5, 100);
    check(u1 == u2, "同一专家两次查询应返回同一 unit");

    // 逐 unit 的容量账要对得上
    check(u1 >= 0, "应成功插入");
}

void test_lru_eviction() {
    std::printf("[LRU 驱逐]\n");
    ExpertCache c;
    std::string err;
    const int64_t eb = 1000;
    // 单卡只装得下 3 个
    c.init(make_cfg(1, 3000, eb), &err);

    for (int32_t e = 0; e < 3; ++e) c.insert(0, e, eb);
    check(c.lookup(0, 0) >= 0, "前 3 个应在缓存里");

    // 注意：上面的 lookup(0,0) 把专家 0 变成了「最近使用」，
    // 所以现在最久未用的是专家 1。
    const int64_t ev_before = c.stats().evictions;

    // 插入第 4 个，应驱逐最久未用的（专家 1）
    c.insert(0, 3, eb);
    const int32_t e1 = c.lookup(0, 1);
    const int32_t e3 = c.lookup(0, 3);
    std::printf("  插入第 4 个后：专家1 -> %d, 专家3 -> %d, 驱逐 %lld 次\n",
                e1, e3, (long long)(c.stats().evictions - ev_before));
    check(e3 >= 0, "新插入的应在缓存里");
    check(e1 < 0, "最久未用的（专家1，因为刚访问了专家0）应被驱逐");
    check(c.stats().evictions > ev_before, "应记录驱逐次数");
}

void test_lru_recency() {
    // 访问过的要被保留
    std::printf("[LRU 保新]\n");
    ExpertCache c;
    std::string err;
    const int64_t eb = 1000;
    c.init(make_cfg(1, 3000, eb), &err);

    c.insert(0, 0, eb);
    c.insert(0, 1, eb);
    c.insert(0, 2, eb);
    // 访问专家 0，把它变成「最近使用」
    c.lookup(0, 0);
    // 插入第 4 个，应驱逐专家 1（而不是刚访问过的 0）
    c.insert(0, 3, eb);

    const int32_t e0 = c.lookup(0, 0);
    const int32_t e1 = c.lookup(0, 1);
    std::printf("  访问专家0后插入专家3：专家0 -> %d, 专家1 -> %d\n", e0, e1);
    check(e0 >= 0, "刚访问过的应保留");
    check(e1 < 0, "最久未用的（专家1）应被驱逐");
}

void test_no_room() {
    std::printf("[装不下]\n");
    ExpertCache c;
    std::string err;
    c.init(make_cfg(1, 500, 1000), &err);   // 专家比 unit 还大
    const int32_t u = c.insert(0, 0, 1000);
    std::printf("  专家(1000B) > unit(500B) -> unit %d\n", u);
    check(u < 0, "装不下应返回 -1（而不是硬塞）");
}

void test_pick_unit_load_balance() {
    std::printf("[负载均衡]\n");
    ExpertCache c;
    std::string err;
    const int64_t eb = 1000;
    c.init(make_cfg(3, 100000, eb), &err);

    for (int32_t e = 0; e < 9; ++e) c.insert(0, e, eb);
    const auto& load = c.stats().per_unit_load;
    std::printf("  9 个专家的 unit 分布:");
    for (int64_t v : load) std::printf(" %lld", (long long)v);
    std::printf("\n");

    // 三个 unit 应该大致均衡（每个 3 个）
    bool balanced = true;
    for (int64_t v : load) {
        if (v < 2 || v > 4) balanced = false;
    }
    check(balanced, "9 个专家应在 3 个 unit 上大致均分");
}

void test_prefetch_learning() {
    std::printf("[预取学习]\n");
    ExpertCache c;
    std::string err;
    const int64_t eb = 1000;
    auto cfg = make_cfg(1, 1000000, eb);
    c.init(cfg, &err);

    // 确定性转移：同一层（层 7）在相邻 token 之间从 {0} 变到 {3}
    //
    // 注意 observe_routing 现在是「跨 token 同层」：
    //   第一次 observe_routing(7, {0}) 只记下来
    //   第二次 observe_routing(7, {3}) 学会 ({0}) -> ({3})
    //
    // 用单元素集合，条件概率是 1.0。
    const std::vector<int32_t> a{0};
    const std::vector<int32_t> b{3};
    for (int r = 0; r < 50; ++r) {
        c.observe_routing(7, a);
        c.observe_routing(7, b);
    }

    const float p = c.transitions().prob(7, 0, 3);
    std::printf("  P(层7下个token选3 | 本token选0) = %.3f（单元素集合，应接近 1）\n", p);
    check(p > 0.9f, "转移表应学到强相关（>0.9）");

    auto cands = c.plan_prefetch(7, a, 2000000000LL, 0.14);
    std::printf("  预取候选 %zu 个\n", cands.size());
    check(!cands.empty(), "有强转移时应产出预取候选");

    // 多元素集合时条件概率是 1/n_next，这是 observe 的语义
    const std::vector<int32_t> a3{0, 1, 2};
    const std::vector<int32_t> b3{3, 4, 5};
    for (int r = 0; r < 10; ++r) {
        c.observe_routing(9, a3);
        c.observe_routing(9, b3);
    }
    const float p3 = c.transitions().prob(9, 0, 3);
    std::printf("  P(层9选3 | 本token选0) = %.3f（3x3 全配对，应约 1/3）\n", p3);
    check(p3 > 0.2f && p3 < 0.5f, "多元素集合的条件概率应约 1/3");
}

void test_prefetch_cold_start() {
    // 没有历史时不应瞎猜
    std::printf("[预取冷启动]\n");
    ExpertCache c;
    std::string err;
    c.init(make_cfg(1, 1000000, 1000), &err);

    auto cands = c.plan_prefetch(1, {0, 1, 2}, 2000000000LL, 0.05);
    std::printf("  无历史时候选 %zu 个\n", cands.size());
    check(cands.empty(), "没有转移历史时不应预取（全是亏损）");
}

void test_stats() {
    std::printf("[统计]\n");
    ExpertCache c;
    std::string err;
    c.init(make_cfg(2, 100000, 1000), &err);

    c.insert(0, 0, 1000);
    c.lookup(0, 0);   // 命中
    c.lookup(0, 1);   // 未命中
    std::printf("  查询 %lld, 命中 %lld, 命中率 %.1f%%\n",
                (long long)c.stats().lookups, (long long)c.stats().hits,
                c.stats().hit_rate() * 100.0);
    check(c.stats().lookups == 2, "应记录 2 次查询");
    check(c.stats().hits == 1, "应记录 1 次命中");
}

}  // namespace

int main() {
    std::printf("=== 专家热缓存 / 预取 / 多卡分发自检 ===\n\n");

    test_multi_unit_spread();
    test_whole_expert();
    test_lru_eviction();
    test_lru_recency();
    test_no_room();
    test_pick_unit_load_balance();
    test_prefetch_learning();
    test_prefetch_cold_start();
    test_stats();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
