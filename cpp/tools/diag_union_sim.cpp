// ============================================================================
// diag_union_sim.cpp —— 并集调度器单测 + S2 收益仿真
//
// 1) 单测 build_union_plan：并集大小、不丢选择、排序、越界丢弃
// 2) 仿真：384 专家 / 每 token 选 6 个，n_tok = 1..128
//    报 并集大小、权重流量比、每个专家平均被几个 token 用到
//
// 关键结论要看清一件事：并集里大多数专家只被 1 个 token 用到，
// 所以 gemv_q5k_batched 那种「x-batched」对单个专家几乎无效 ——
// **S2 的收益全在「少读几遍权重」**，不在 x 方向摊薄。
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "moe_union.hpp"

using namespace dsv41;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

static void unit_tests() {
    std::printf("=== 单测 build_union_plan ===\n");
    // 手工构造：3 token × 2 选，专家 {0,1} {1,2} {0,3}
    const int32_t picks[] = {0, 1, 1, 2, 0, 3};
    const float wts[] = {0.5f, 0.5f, 0.3f, 0.7f, 0.2f, 0.8f};
    int32_t dropped = -1;
    UnionPlan p = build_union_plan(picks, wts, 3, 2, 8, &dropped);
    check(dropped == 0, "无越界丢弃");
    check(p.n_tasks() == 4, "并集 4 个专家（0,1,2,3）");
    check(p.n_picks() == 6, "总选择数 6 未丢");
    bool sorted = true;
    for (size_t i = 1; i < p.tasks.size(); ++i) {
        if (p.tasks[i - 1].expert >= p.tasks[i].expert) sorted = false;
    }
    check(sorted, "tasks 按 expert 升序");
    // 专家 0 被 token 0 和 token 2 用到
    const UnionTask* e0 = nullptr;
    for (const auto& t : p.tasks) {
        if (t.expert == 0) e0 = &t;
    }
    check(e0 != nullptr && e0->n_tokens() == 2, "专家 0 被 2 个 token 用到");
    check(e0 != nullptr && e0->tokens[0] == 0 && e0->tokens[1] == 2,
          "专家 0 的 token 下标升序且正确");
    check(e0 != nullptr && e0->weights[0] == 0.5f && e0->weights[1] == 0.2f,
          "权重与 token 对齐");
    const double ratio = union_traffic_ratio(p, 3);
    check(std::fabs(ratio - 4.0 / 6.0) < 1e-9, "流量比 = 4/6");

    // 越界
    const int32_t picks2[] = {0, 99, -1, 2};
    int32_t d2 = 0;
    UnionPlan p2 = build_union_plan(picks2, wts, 2, 2, 8, &d2);
    check(d2 == 2, "越界与负数各丢 1 个");
    check(p2.n_tasks() == 2, "剩 2 个专家");

    // 空输入不崩
    UnionPlan p3 = build_union_plan(nullptr, nullptr, 0, 0, 0, &dropped);
    check(p3.n_tasks() == 0, "空输入返回空表");
    std::printf("\n");
}

static void simulate() {
    std::printf("=== S2 收益仿真：384 专家 / 每 token 选 6 ===\n");
    std::printf("  %-6s %-8s %-10s %-12s %-10s %s\n", "n_tok", "总选择",
                "并集专家", "权重流量比", "平均复用", "只被1个token用的占比");
    const int32_t k = 6, n_exp = 384;
    std::mt19937 rng(20261129u);
    for (int32_t n_tok : {1, 2, 4, 8, 16, 32, 64, 128}) {
        // 每个 token 随机选 6 个不重复的专家（近似真实 top-k 的分布）
        std::vector<int32_t> picks(static_cast<size_t>(n_tok) * k);
        std::vector<float> wts(static_cast<size_t>(n_tok) * k, 1.0f);
        std::vector<int32_t> pool(n_exp);
        for (int32_t t = 0; t < n_tok; ++t) {
            for (int32_t e = 0; e < n_exp; ++e) pool[static_cast<size_t>(e)] = e;
            // 部分洗牌取前 k
            for (int32_t j = 0; j < k; ++j) {
                const int32_t r = j + static_cast<int32_t>(
                                          rng() % static_cast<uint32_t>(n_exp - j));
                std::swap(pool[static_cast<size_t>(j)],
                          pool[static_cast<size_t>(r)]);
                picks[static_cast<size_t>(t) * k + j] =
                    pool[static_cast<size_t>(j)];
            }
        }
        UnionPlan p = build_union_plan(picks.data(), wts.data(), n_tok, k,
                                       n_exp, nullptr);
        int32_t singles = 0;
        for (const auto& t : p.tasks) {
            if (t.n_tokens() == 1) ++singles;
        }
        const int32_t picks_total = n_tok * k;
        std::printf("  %-6d %-8d %-10d %-12.3f %-10.2f %.0f%%\n", n_tok,
                    picks_total, p.n_tasks(),
                    union_traffic_ratio(p, n_tok),
                    static_cast<double>(picks_total) /
                        static_cast<double>(p.n_tasks()),
                    100.0 * static_cast<double>(singles) /
                        static_cast<double>(p.n_tasks()));
    }
    std::printf(
        "\n  读法：权重流量比 = 并集方案要搬的专家份数 / 逐 token 方案。\n"
        "  平均复用接近 1、且「只被1个token用」占比很高 -> x-batched 帮不上，\n"
        "  S2 的收益全在「少读几遍权重」这一项。\n");
}

int main() {
    unit_tests();
    simulate();
    std::printf("\n=== %s（%d 项失败）===\n", g_fail == 0 ? "全部通过" : "有失败",
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
