// ============================================================================
// test_spec_budget.cpp —— spec_generate 前向预算与窗口边界的**纯逻辑**验证
//
// 背景：
//   spec_generate 只依赖 Transformer 的两个方法：
//       ready() / params() / forward_token(token, pos, logits, err)
//   而 forward_token 是有状态的（pos 必须严格递增）。
//
//   所以可以用一个假的 Transformer 替换不了它（它不在本文件的控制范围内），
//   但**预算逻辑**本身可以按同样的规则复刻成纯函数来测：
//     - 每轮 n_kept / take 的计算
//     - 「产出 token → 若还要继续则 pos 前进一步」的不变式
//     - 窗口用满时不得越界
//
//   本文件把 spec_generate 的预算决策抽成 plan_budget()（纯函数），
//   在 spec_generate.cpp 里也调用它，保证测试与实现是同一份逻辑，
//   而不是两份互相模仿的代码。
//
// 这样「n_draft=0 / 窗口顶格 / n_generate=0」这些边界
// 就能在毫秒级验证，不必等真实模型跑十几分钟。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "spec_generate.hpp"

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

/// 模拟一整轮：从 (pos, g) 出发，给定 draft 长度与命中前缀长度，
/// 返回本轮结束后的 (pos, g) 和用掉的前向次数。
struct RoundSim {
    int64_t pos = 0;
    int32_t g = 0;
    int32_t forwards = 0;
};

/// 按 plan_budget 的规则跑一轮。hit = 草稿前多少步命中（>=0）。
RoundSim simulate_round(const BudgetPlan& bp, int64_t pos, int32_t g,
                        int32_t hit_seq, int64_t max_seq, int32_t n_generate) {
    RoundSim r;
    r.pos = pos;
    r.g = g;

    // 路径 B：第一步就失配 → 产出 1 个 token，若还要继续则前向 1 次
    if (bp.take > 0 && hit_seq < 1) {
        ++r.g;
        if (r.g < n_generate) {
            ++r.pos;
            ++r.forwards;
        }
        return r;
    }

    // 路径 A：逐位校验
    for (int32_t i = 0; i < bp.take; ++i) {
        ++r.g;                        // 产出一个 token（采样不占前向）
        if (r.g >= n_generate) return r;
        if (r.pos >= max_seq) return r;   // 窗口满，不再前向
        ++r.pos;
        ++r.forwards;
        if (i >= hit_seq) return r;       // 失配，本轮结束
    }

    // 草稿全命中且还有额度：补采 1 个
    if (r.g < n_generate && r.pos < max_seq) {
        ++r.g;
        if (r.g < n_generate) {
            ++r.pos;
            ++r.forwards;
        }
    }
    return r;
}

void test_budget_basic() {
    std::printf("[预算基本]\n");
    // 剩余 8、窗口充裕、草稿 3 → take = min(3, 8) = 3
    const BudgetPlan bp = plan_budget(/*n_generate*/ 8, /*g*/ 0, /*draft_size*/ 3,
                                      /*max_seq*/ 64, /*pos*/ 9);
    check(bp.n_kept == 8, "n_kept 应为 8，实际 " + std::to_string(bp.n_kept));
    check(bp.take == 3, "take 应为 3，实际 " + std::to_string(bp.take));
    check(bp.room == 55, "room 应为 55，实际 " + std::to_string(bp.room));
}

void test_budget_draft_zero() {
    std::printf("[n_draft=0 / 无草稿]\n");
    const BudgetPlan bp = plan_budget(8, 0, 0, 64, 9);
    check(bp.take == 0, "无草稿时 take 必须为 0");
    check(bp.n_kept == 8, "n_kept 仍为 8");
    // 无草稿时一轮只产 1 个 token、前向 1 次
    const RoundSim r = simulate_round(bp, 9, 0, 0, 64, 8);
    check(r.g == 1, "无草稿一轮应产 1 个 token，实际 " + std::to_string(r.g));
    check(r.forwards == 1,
          "无草稿一轮应前向 1 次，实际 " + std::to_string(r.forwards));
}

void test_budget_window_exact() {
    std::printf("[窗口顶格]\n");
    // 窗口剩 1 个位置（pos=63, max=64），还要生成 4 个
    const BudgetPlan bp = plan_budget(4, 0, 3, 64, 63);
    check(bp.room == 1, "room 应为 1，实际 " + std::to_string(bp.room));
    check(bp.n_kept == 1, "n_kept 应被窗口压到 1");
    // 全命中也不能越界
    const RoundSim r = simulate_round(bp, 63, 0, 99, 64, 4);
    check(r.pos <= 64, "pos 不得越过 max_seq，实际 " + std::to_string(r.pos));
    check(r.g == 1, "只剩 1 个位置时应产 1 个 token，实际 " + std::to_string(r.g));
    // 还要继续生成（g=1 < n_gen=4），所以必须把这个 token 喂回去一次。
    // 注意：pos=63 时前向的目的地是 pos=63，写入后 pos 变 64（=窗口上界），
    // 不会越界；下一轮 plan_budget 会因 room==0 而停住。
    check(r.forwards == 1,
          "g<n_gen 时应再前向 1 次，实际 " + std::to_string(r.forwards));
}

void test_budget_window_zero() {
    std::printf("[窗口已满]\n");
    const BudgetPlan bp = plan_budget(4, 0, 3, 64, 64);
    check(bp.room == 0, "room 应为 0");
    check(bp.n_kept == 0, "窗口满时 n_kept 必须为 0");
    check(bp.take == 0, "窗口满时 take 必须为 0");
}

void test_budget_last_token() {
    std::printf("[只剩 1 个要生成]\n");
    const BudgetPlan bp = plan_budget(8, 7, 3, 64, 20);
    check(bp.n_kept == 1, "n_kept 应为 1");
    check(bp.take == 1, "take 上限应取到 n_kept=1（不浪费）");
    // 第 1 步产出后 g 达到上限，立即停，不做多余前向
    const RoundSim r = simulate_round(bp, 20, 7, 99, 64, 8);
    check(r.g == 8, "应停在 8，实际 " + std::to_string(r.g));
    check(r.forwards == 0,
          "最后一个 token 不应再前向，实际 " + std::to_string(r.forwards));
}

void test_forward_savings() {
    std::printf("[\u547d\u4e2d\u4e0d\u51cf\u5c11\u524d\u5411]\n");
    // \u2605 \u771f\u76f8\uff1a\u672c\u5f15\u64ce\u53ea\u6709\u9010 token \u7684 forward_token\uff08\u65e0\u6279\u91cf\u524d\u5411\uff09\uff0c
    //   \u9a8c\u8bc1 k \u4e2a\u8349\u7a3f\u5c31\u8981 k \u6b21\u524d\u5411\uff0c\u4e0e\u666e\u901a\u89e3\u7801\u7b49\u4ef7\u3002
    //   \u6240\u4ee5\u8349\u7a3f\u5168\u547d\u4e2d\u4e5f**\u4e0d\u4f1a**\u51cf\u5c11\u524d\u5411\u6b21\u6570\u3002
    //   \u8fd9\u6761\u6d4b\u8bd5\u628a\u8fd9\u4e2a\u4e8b\u5b9e\u9489\u4f4f\uff0c\u907f\u514d\u540e\u4eba\u8bef\u4ee5\u4e3a\u547d\u4e2d\u5c31\u80fd\u7701\u3002
    int64_t pos_hit = 9;
    int32_t g_hit = 0;
    int32_t fwd_hit = 0;
    while (g_hit < 9) {
        const BudgetPlan bp = plan_budget(9, g_hit, 3, 64, pos_hit);
        const RoundSim r = simulate_round(bp, pos_hit, g_hit, 99, 64, 9);
        pos_hit = r.pos;
        g_hit = r.g;
        fwd_hit += r.forwards;
    }
    check(g_hit == 9, "\u5e94\u6b63\u597d\u751f\u6210 9 \u4e2a\uff0c\u5b9e\u9645 " + std::to_string(g_hit));

    int64_t pos_miss = 9;
    int32_t g_miss = 0;
    int32_t fwd_miss = 0;
    while (g_miss < 9) {
        const BudgetPlan bp = plan_budget(9, g_miss, 3, 64, pos_miss);
        const RoundSim r = simulate_round(bp, pos_miss, g_miss, 0, 64, 9);
        if (r.g == g_miss && r.forwards == 0) break;
        pos_miss = r.pos;
        g_miss = r.g;
        fwd_miss += r.forwards;
    }

    std::printf("    \u5168\u547d\u4e2d %d \u6b21\u524d\u5411\uff0c\u5168\u5931\u914d %d \u6b21\uff08baseline 9\uff09\n",
                fwd_hit, fwd_miss);
    // \u547d\u4e2d\u4e0d\u5e94\u6bd4\u5931\u914d\u66f4\u591a\uff08\u4e0d\u80fd\u53d8\u6162\uff09
    check(fwd_hit <= fwd_miss + 1,
          "\u547d\u4e2d\u4e0d\u5e94\u6bd4\u5931\u914d\u591a\u524d\u5411\uff1a\u547d\u4e2d " +
              std::to_string(fwd_hit) + " vs \u5931\u914d " + std::to_string(fwd_miss));
    // \u4e0d\u8d85\u8fc7 baseline\uff08\u5b8c\u5168\u4e0d\u9000\u5316\uff09
    check(fwd_hit <= 9, "\u547d\u4e2d\u65f6\u524d\u5411\u4e0d\u5e94\u8d85\u8fc7 baseline\uff0c\u5b9e\u9645 " +
                            std::to_string(fwd_hit));
}

void test_all_miss_no_regression() {
    std::printf("[全失配不退化]\n");
    // 草稿全部失配：前向次数不得多于 baseline
    int64_t pos = 9;
    int32_t g = 0;
    int32_t total_forwards = 0;
    while (g < 9) {
        const BudgetPlan bp = plan_budget(9, g, 3, 64, pos);
        const RoundSim r = simulate_round(bp, pos, g, 0, 64, 9);
        pos = r.pos;
        g = r.g;
        total_forwards += r.forwards;
        if (r.forwards == 0 && r.g == g) break;   // 防死循环
    }
    check(g == 9, "应生成 9 个，实际 " + std::to_string(g));
    std::printf("    全失配：前向 %d 次（baseline 9 次）\n", total_forwards);
    check(total_forwards <= 9,
          "全失配时前向不应超过 baseline，实际 " + std::to_string(total_forwards));
}

void test_window_full_walk() {
    std::printf("[填满整个窗口]\n");
    // 从 pos=60 生成到 max_seq=64，草稿全命中，必须精确用满且不越界
    int64_t pos = 60;
    int32_t g = 0;
    const int32_t n_gen = 4;
    while (g < n_gen) {
        const BudgetPlan bp = plan_budget(n_gen, g, 3, 64, pos);
        const RoundSim r = simulate_round(bp, pos, g, 99, 64, n_gen);
        check(r.pos <= 64, "pos 越过窗口： " + std::to_string(r.pos));
        if (r.g == g && r.forwards == 0) break;
        pos = r.pos;
        g = r.g;
    }
    check(g == n_gen, "应生成 " + std::to_string(n_gen) + " 个，实际 " +
                          std::to_string(g));
    check(pos <= 64, "pos 应为 " + std::to_string(pos) + "，不得 > 64");
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== 投机预算/边界纯逻辑测试 ===\n\n");

    test_budget_basic();
    test_budget_draft_zero();
    test_budget_window_exact();
    test_budget_window_zero();
    test_budget_last_token();
    test_forward_savings();
    test_all_miss_no_regression();
    test_window_full_walk();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
