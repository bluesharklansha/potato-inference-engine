// ============================================================================
// test_spec_decode.cpp -- 投机解码逻辑自检
//
// 只测纯逻辑（draft 生成 + 验证判定），不涉及模型。
// 这样可以在没有真实权重的情况下验证算法正确性。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "spec_decode.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void test_ngram_exact() {
    // 序列里重复出现相同上下文时，应猜出后继
    NgramDrafter d;
    d.configure(3, 4);   // order=3 => 上下文 2 个 token

    // 1 2 3 4 5 ... 1 2
    for (int t : {1, 2, 3, 4, 5, 6, 7, 8}) d.push(t);
    d.push(1);
    d.push(2);

    std::vector<int32_t> out;
    const int32_t n = d.propose(&out);
    check(n > 0, "应能猜出后继，实际猜了 " + std::to_string(n) + " 个");
    if (n > 0) {
        check(out[0] == 3, "上下文 (1,2) 之后应猜 3，实际 " +
                               std::to_string(out[0]));
    }
    if (n > 1) check(out[1] == 4, "第二个应猜 4");
    if (n > 2) check(out[2] == 5, "第三个应猜 5");
}

void test_ngram_no_match() {
    NgramDrafter d;
    d.configure(3, 4);
    for (int i = 0; i < 10; ++i) d.push(i * 10);   // 全不同

    std::vector<int32_t> out;
    const int32_t n = d.propose(&out);
    check(n == 0, "无重复上下文时不应猜，实际 " + std::to_string(n));
}

void test_ngram_short() {
    NgramDrafter d;
    d.configure(4, 4);   // 需要 3 个上下文
    d.push(1);
    d.push(2);

    std::vector<int32_t> out;
    check(d.propose(&out) == 0, "序列太短时不应猜");
}

void test_ngram_reset() {
    NgramDrafter d;
    d.configure(2, 2);   // 上下文 1 个 token
    for (int i = 0; i < 5; ++i) { d.push(1); d.push(2); }
    std::vector<int32_t> out;
    check(d.propose(&out) > 0, "应能猜");

    d.reset();
    check(d.size() == 0, "reset 后应为空");
    check(d.propose(&out) == 0, "reset 后不应猜");
}

void test_verify_all_accept() {
    // draft 全部匹配
    std::vector<int32_t> draft = {10, 20, 30};
    std::vector<int32_t> argmax = {10, 20, 30, 40};

    const VerifyResult r = verify_greedy(draft, argmax);
    check(r.ok, "应成功");
    check(r.accepted == 3, "应全接受 3 个，实际 " + std::to_string(r.accepted));
    check(r.correction == 40, "纠正 token 应为 40（第 4 个 argmax），实际 " +
                                  std::to_string(r.correction));
}

void test_verify_partial() {
    // 第 2 个开始分歧
    std::vector<int32_t> draft = {10, 20, 30};
    std::vector<int32_t> argmax = {10, 99, 30, 40};

    const VerifyResult r = verify_greedy(draft, argmax);
    check(r.ok, "应成功");
    check(r.accepted == 1, "应接受 1 个，实际 " + std::to_string(r.accepted));
    check(r.correction == 99, "纠正应为 99，实际 " + std::to_string(r.correction));
}

void test_verify_first_wrong() {
    std::vector<int32_t> draft = {10, 20};
    std::vector<int32_t> argmax = {77, 20, 30};

    const VerifyResult r = verify_greedy(draft, argmax);
    check(r.accepted == 0, "第一个就错，应接受 0 个");
    check(r.correction == 77, "纠正应为 77");
}

void test_verify_empty() {
    std::vector<int32_t> draft;
    std::vector<int32_t> argmax = {5, 6};
    const VerifyResult r = verify_greedy(draft, argmax);
    check(r.ok, "空 draft 应成功");
    check(r.accepted == 0, "空 draft 接受 0 个");
    check(r.correction == 5, "空 draft 时纠正应为 argmax[0]");

    // 空 argmax 应失败
    std::vector<int32_t> empty_argmax;
    const VerifyResult r2 = verify_greedy(draft, empty_argmax);
    check(!r2.ok, "空 argmax 应失败");
}

void test_verify_greedy_is_lossless() {
    // 关键性质：贪心验证的结果必须与「逐 token 贪心」完全一致。
    // 构造一个随机 argmax 序列，验证接受+纠正后的输出序列相同。
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<int32_t> argmax;
        for (int i = 0; i < 6; ++i) {
            argmax.push_back((trial * 7 + i * 13) % 11);
        }
        // draft 取 argmax 的一个前缀（可能带错）
        std::vector<int32_t> draft;
        const int32_t n_draft = 1 + (trial % 4);
        for (int i = 0; i < n_draft && i < 6; ++i) {
            int32_t v = argmax[static_cast<size_t>(i)];
            if (i == n_draft - 1 && (trial % 3 == 0)) v = (v + 1) % 11;
            draft.push_back(v);
        }

        const VerifyResult r = verify_greedy(draft, argmax);

        // 重建输出：接受的 draft + 纠正
        std::vector<int32_t> got;
        for (int i = 0; i < r.accepted; ++i) {
            got.push_back(draft[static_cast<size_t>(i)]);
        }
        if (r.correction >= 0) got.push_back(r.correction);

        // 参照：逐 token 贪心
        std::vector<int32_t> want;
        for (size_t i = 0; i < got.size() && i < argmax.size(); ++i) {
            want.push_back(argmax[i]);
        }

        bool same = (got.size() == want.size());
        if (same) {
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != want[i]) { same = false; break; }
            }
        }
        if (!same) {
            std::printf("    trial %d: 结果与逐 token 贪心不一致\n", trial);
            check(false, "贪心验证必须无损");
            return;
        }
    }
    check(true, "50 组随机用例：贪心验证与逐 token 贪心一致");
}

void test_probabilistic() {
    // target 概率高 => 高接受率
    check(accept_probabilistic(0.9f, 0.1f, 0.5f), "target 9x draft 应接受");
    check(!accept_probabilistic(0.1f, 0.9f, 0.5f),
          "target 远低于 draft 应拒绝");
    // 相等时应接受（u < 1）
    check(accept_probabilistic(0.5f, 0.5f, 0.9f), "相等时应接受");
    // u 很大时仍要 u < ratio
    check(!accept_probabilistic(0.2f, 0.8f, 0.5f), "ratio=0.25, u=0.5 应拒绝");
    // draft 概率为 0 应无条件接受
    check(accept_probabilistic(0.5f, 0.0f, 0.99f), "draft_p=0 应接受");
    // target 为 0 应拒绝
    check(!accept_probabilistic(0.0f, 0.5f, 0.01f), "target_p=0 应拒绝");
}

void test_stats() {
    SpecStats s;
    s.draft_proposed = 100;
    s.draft_accepted = 60;
    check(std::fabs(s.acceptance_rate() - 0.6) < 1e-9, "接受率应为 0.6");

    SpecStats z;
    check(z.acceptance_rate() == 0.0, "空统计接受率应为 0");

    std::printf("  %s\n", s.describe().c_str());
}

}  // namespace

int main() {
    std::printf("=== 投机解码逻辑自检 ===\n\n");

    std::printf("[ngram exact]\n");       test_ngram_exact();
    std::printf("[ngram no match]\n");    test_ngram_no_match();
    std::printf("[ngram short]\n");       test_ngram_short();
    std::printf("[ngram reset]\n");       test_ngram_reset();
    std::printf("[verify all accept]\n"); test_verify_all_accept();
    std::printf("[verify partial]\n");    test_verify_partial();
    std::printf("[verify first wrong]\n");test_verify_first_wrong();
    std::printf("[verify empty]\n");      test_verify_empty();
    std::printf("[lossless]\n");          test_verify_greedy_is_lossless();
    std::printf("[probabilistic]\n");     test_probabilistic();
    std::printf("[stats]\n");             test_stats();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
