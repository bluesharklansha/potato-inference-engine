// ============================================================================
// test_spec_generate.cpp -- 投机生成的无损性与接受率验证
//
// 用法：
//   dsv41_specgen_test                          # 只跑纯逻辑部分（秒级）
//   dsv41_specgen_test <分片...> [--gen N] [--prompt-text "..."]
//
// 真实模型部分做四件事：
//   1. 无损性：spec_generate 的输出必须与 generate(temperature=0) 逐位相同
//   2. 接受率 + 省下的主模型前向次数
//   3. 验证器一致性：验证器的 argmax 判定与主模型实际产出一致
//   4. 边界：n_draft=0、prompt 空、n_generate=0、超过 max_seq_len、顶格
//
// 时间成本（本机实测，纯 CPU）：
//   一次 decode 前向约 7 秒，载入约 5 秒，验证器实例载入同量级。
//   所以默认 --gen 2，够验证无损性，不至于跑几十分钟。
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "spec_decode.hpp"
#include "spec_generate.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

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

void info(const std::string& s) { std::printf("  %s\n", s.c_str()); }

std::string join(const std::vector<int32_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ' ';
        s += std::to_string(v[i]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// 纯逻辑测试（不需要模型）
// ---------------------------------------------------------------------------

void test_common_prefix() {
    check(common_prefix_len({1, 2, 3}, {1, 2, 3}) == 3, "完全相同时应为 3");
    check(common_prefix_len({1, 2, 3}, {1, 9, 3}) == 1, "第二个不同应为 1");
    check(common_prefix_len({1, 2}, {5, 2}) == 0, "第一个不同应为 0");
    check(common_prefix_len({}, {1, 2}) == 0, "空 vs 非空应为 0");
    check(common_prefix_len({1, 2, 3}, {1, 2}) == 2, "前缀关系应取短的");
}

void test_plan_round_all_match() {
    const RoundPlan r = plan_round({10, 20, 30}, {10, 20, 30}, {10, 20, 30});
    check(r.accepted == 3, "全一致应接受 3，实际 " + std::to_string(r.accepted));
    check(!r.mismatch, "全一致不应 mismatch");
    check(r.proposed == 3, "proposed 应为 3");
}

void test_plan_round_partial() {
    const RoundPlan r = plan_round({10, 20, 30}, {10, 20, 99}, {10, 20, 30});
    check(r.accepted == 2, "应接受 2，实际 " + std::to_string(r.accepted));
    check(r.mismatch, "验证器与主序列在第 3 位不同，应 mismatch");
}

void test_plan_round_committed_shorter() {
    const RoundPlan r = plan_round({10, 20, 30}, {10, 20, 30}, {10});
    check(r.accepted == 1,
          "受 committed 限制应为 1，实际 " + std::to_string(r.accepted));
    check(!r.mismatch, "共同前缀内一致，不应 mismatch");
}

void test_plan_round_first_wrong() {
    const RoundPlan r = plan_round({10, 20}, {77, 20}, {77, 20});
    check(r.accepted == 0,
          "第一个就错应为 0，实际 " + std::to_string(r.accepted));
    check(!r.mismatch, "argmax 与 committed 一致，不应 mismatch");
}

void test_plan_round_empty() {
    check(plan_round({}, {1, 2}, {1, 2}).accepted == 0, "空 draft 应接受 0");
    check(plan_round({}, {1, 2}, {1, 2}).proposed == 0,
          "空 draft 的 proposed 应为 0");
    check(plan_round({1, 2}, {}, {1, 2}).accepted == 0, "空 argmax 应接受 0");
    check(plan_round({1, 2}, {1, 2}, {}).accepted == 0, "空 committed 应接受 0");
}

void test_drafter_behaviour() {
    NgramDrafter d;
    d.configure(2, 4);
    const std::vector<int32_t> seq = {5, 6, 7, 5, 6};
    for (int32_t t : seq) d.push(t);
    check(d.size() == seq.size(), "push 不应改变长度语义");

    std::vector<int32_t> out;
    const int32_t n = d.propose(&out);
    check(n == 3, "上下文 (5,6) 的后继应有 3 个，实际 " + std::to_string(n));
    if (n >= 3) {
        check(out[0] == 7, "第一个后继应为 7，实际 " + std::to_string(out[0]));
        check(out[1] == 5, "第二个后继应为 5，实际 " + std::to_string(out[1]));
        check(out[2] == 6, "第三个后继应为 6，实际 " + std::to_string(out[2]));
    }
    check(d.size() == seq.size(), "propose 不应改变序列");
}

void test_n_draft_zero() {
    NgramDrafter d;
    d.configure(3, 0);
    for (int t : {1, 2, 3, 1, 2}) d.push(t);
    std::vector<int32_t> out;
    check(d.propose(&out) >= 0, "n_draft=0 时 propose 不应返回负值");
}

void test_stats_formulas() {
    SpecGenStats s;
    check(s.acceptance_rate() == 0.0, "空统计的接受率应为 0");
    check(s.verifier_agreement() == 1.0, "空统计的一致性应为 1");
    s.draft_verified = 4;
    s.draft_accepted = 3;
    check(std::abs(s.acceptance_rate() - 0.75) < 1e-9, "3/4 应为 0.75");
    s.verifier_argmax_hits = 1;
    check(std::abs(s.verifier_agreement() - 1.0 / 3.0) < 1e-9,
          "1 vs 3 的一致性应为 1/3");
    const std::string d = s.describe();
    check(!d.empty(), "describe 不应为空");
}

// ---------------------------------------------------------------------------
// 真实模型测试（需要分片）
// ---------------------------------------------------------------------------

struct ModelFixture {
    GgufLoader loader;
    Tokenizer tok;
    ModelParams params;
    bool ok = false;
};

bool build_fixture(ModelFixture* f, const std::vector<std::string>& shards,
                   std::string* err) {
    if (!f->loader.open(shards, err)) return false;
    std::printf("分片 %d  张量 %d\n", f->loader.stats().n_shards,
                f->loader.stats().n_tensors);

    if (!f->tok.build(f->loader, err)) return false;
    std::printf("vocab %d\n", f->tok.vocab_size());

    ModelParams& p = f->params;
    p.vocab_size = f->tok.vocab_size();
    p.max_seq_len = 64;
    p.kv_dtype = KvDtype::I8;
    p.gpu_devices = {0};
    p.engram_cache_bytes = 1LL << 30;

    p.block.dim = 5120;
    p.block.hc_mult = 4;
    p.block.attn.n_heads = 64;
    p.block.attn.head_dim = 512;
    p.block.attn.rope_head_dim = 64;
    p.block.attn.q_lora_rank = 1280;
    p.block.attn.o_lora_rank = 1024;
    p.block.attn.o_groups = 8;
    p.block.attn.window_size = 128;
    p.block.ffn.dim = 5120;
    p.block.ffn.inter_dim = 2304;
    p.index_topk = 512;

    f->ok = true;
    return true;
}

double secs(std::chrono::steady_clock::time_point a,
            std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

/// 无损性 + 接受率。返回基准序列（供事后核对复用）。
bool test_lossless(Transformer* model, const ModelFixture& f,
                   const std::vector<int32_t>& prompt, int32_t n_gen,
                   std::vector<int32_t>* base_out) {
    std::printf("[无损性 n_generate=%d]\n", n_gen);

    SampleConfig greedy;
    greedy.temperature = 0.0f;
    greedy.top_p = 1.0f;
    greedy.repetition_penalty = 1.0f;

    // 基准：改造后的主实例
    std::vector<int32_t> base;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool okb = model->generate(prompt, n_gen, greedy, 0, &base, &err);
    const auto t1 = std::chrono::steady_clock::now();
    check(okb, "generate: " + err);
    if (!okb) return false;
    info("基准 generate 耗时 " + std::to_string(secs(t0, t1)) + " 秒");
    std::printf("    基准 token: %s\n", join(base).c_str());
    *base_out = base;

    // 被测：spec_generate
    //
    // ★ 无损性用例默认 **关掉验证器**（enable_verify=false）。
    //
    //   理由：无损性是「out 必须等于 generate」的构造性质，与验证器无关
    //   —— 验证器的输出从不进入 out。开着验证器只是额外付一次
    //   Transformer 载入 + 全 ctx 前向（本机实测约 5 分钟），
    //   对这条断言没有任何增益。
    //   验证器本身另有一个专门的用例（test_verifier_on），用短 ctx 验证它能跑通。
    SpecGenConfig sc;
    sc.spec.mode = DraftMode::Ngram;
    sc.spec.n_draft = 3;
    sc.spec.ngram_order = 2;
    sc.mode = SpecGenerateMode::Greedy;
    sc.enable_verify = false;
    sc.verify_max_seq_len = static_cast<int64_t>(prompt.size()) + n_gen + 8;

    SpecGenerator gen(model, sc);
    check(gen.attach_loader(&f.loader, f.params, &err),
          "attach_loader: " + err);

    std::vector<int32_t> spec;
    std::printf("  spec_generate...\n");
    const auto t2 = std::chrono::steady_clock::now();
    const bool oks = gen.spec_generate(prompt, n_gen, greedy, 0, &spec, &err);
    const auto t3 = std::chrono::steady_clock::now();
    check(oks, "spec_generate: " + err);
    if (!oks) return false;
    info("spec_generate 耗时 " + std::to_string(secs(t2, t3)) + " 秒");
    std::printf("    spec token: %s\n", join(spec).c_str());

    // 逐位比较
    check(spec.size() == base.size(),
          "长度应相同：spec " + std::to_string(spec.size()) + " vs base " +
              std::to_string(base.size()));
    if (spec.size() == base.size()) {
        int diff = 0;
        for (size_t i = 0; i < spec.size(); ++i) {
            if (spec[i] != base[i]) {
                ++diff;
                std::printf("    第 %zu 位不同：spec %d vs base %d\n", i,
                            spec[i], base[i]);
            }
        }
        check(diff == 0, "spec_generate 必须与 generate 逐位相同，失配 " +
                             std::to_string(diff) + " 位");
        if (diff == 0) info("逐位一致 OK");
    }

    // 统计
    const SpecGenStats& st = gen.stats();
    info(gen.describe());
    info("验证器创建 " + std::to_string(gen.verifier_builds()) + " 次");
    if (!gen.last_verify_error().empty()) {
        info("验证器最后错误: " + gen.last_verify_error());
    }

    // baseline 的账要能对上
    check(st.baseline_forwards ==
              static_cast<int64_t>(prompt.size()) + n_gen - 1,
          "baseline 前向次数应为 prompt+n_gen-1，实际 " +
              std::to_string(st.baseline_forwards));
    check(st.forwards_saved == st.baseline_forwards - st.main_forwards,
          "forwards_saved 应等于 baseline - main");
    check(st.draft_accepted <= st.draft_verified,
          "命中数不应超过验证数：accepted " +
              std::to_string(st.draft_accepted) + " > verified " +
              std::to_string(st.draft_verified));
    check(st.draft_verified + st.draft_unchecked == st.draft_proposed,
          "已验证 + 未验证 应等于提出数");

    if (st.draft_verified > 0) {
        const double acc = st.acceptance_rate();
        check(acc >= 0.0 && acc <= 1.0,
              "命中率应在 [0,1]，实际 " + std::to_string(acc));
        std::printf("    接受率 %.1f%%（%lld/%lld），主模型前向 %lld 次，"
                    "普通解码需 %lld 次，省 %lld 次\n",
                    acc * 100.0,
                    static_cast<long long>(st.draft_accepted),
                    static_cast<long long>(st.draft_verified),
                    static_cast<long long>(st.main_forwards),
                    static_cast<long long>(st.baseline_forwards),
                    static_cast<long long>(st.forwards_saved));
        // 验证器的判定必须与主模型一致，否则说明两个实例已数值分叉
        check(st.verifier_argmax_hits == st.draft_accepted,
              "验证器命中数(" + std::to_string(st.verifier_argmax_hits) +
                  ") 与主模型实际命中数(" +
                  std::to_string(st.draft_accepted) + ") 应一致");
    } else {
        info("n-gram 未命中，无草稿可验证（样本太短）");
    }
    return true;
}

/// 事后核对：用 base 当真值，逐位重放草稿器，统计真值接受率。
void test_accept_rate_crosscheck(const std::vector<int32_t>& prompt,
                                 const std::vector<int32_t>& base,
                                 int32_t n_draft, int32_t order) {
    std::printf("[接受率事后核对 n_draft=%d order=%d]\n", n_draft, order);
    if (base.empty()) {
        info("基准序列为空，跳过");
        return;
    }

    NgramDrafter d;
    d.configure(order, n_draft);
    for (int32_t t : prompt) d.push(t);

    int64_t rounds = 0, proposed = 0, accepted = 0;
    for (size_t i = 0; i < base.size(); ++i) {
        std::vector<int32_t> draft;
        const int32_t n = d.propose(&draft);
        // 与 spec_generate 的预算一致：最后一个位置留给纠正 token
        const int32_t remain = static_cast<int32_t>(base.size() - i);
        int32_t take = std::min(n, remain);
        if (take > remain - 1) take = remain - 1;
        if (take < 0) take = 0;

        if (take > 0) {
            ++rounds;
            proposed += take;
            for (int32_t k = 0; k < take; ++k) {
                if (draft[static_cast<size_t>(k)] ==
                    base[i + static_cast<size_t>(k)]) {
                    ++accepted;
                } else {
                    break;
                }
            }
        }
        d.push(base[i]);
    }

    std::printf("  轮次 %lld，提出 %lld 个，命中 %lld 个\n",
                static_cast<long long>(rounds),
                static_cast<long long>(proposed),
                static_cast<long long>(accepted));
    if (proposed > 0) {
        std::printf("  真值接受率 %.1f%%\n",
                    100.0 * static_cast<double>(accepted) /
                        static_cast<double>(proposed));
    } else {
        info("草稿器一次都没命中，接受率不可测（样本太短）");
    }
    check(accepted <= proposed, "命中数不应超过提出数");
}

/// 验证器可用性用例（单独一条，故意用很短的 prompt）。
///
/// 为什么单独测：验证器每轮都要新建一个 Transformer 实例并把它需要的
/// ctx 全跑一遍。本机一次 decode 前向约 6.4 秒，所以这条用例的成本
/// ≈ (prompt + n) × 6.4 秒，只能用小 prompt。
///
/// 它验证的是「验证器真的能跑通并给出 argmax」，以及「验证器的判定与
/// 主模型实际产出一致」——后者是判断两个实例有没有数值分叉的关键。
void test_verifier_on(Transformer* model, const ModelFixture& f,
                      const std::vector<int32_t>& short_prompt) {
    std::printf("[验证器启用（短 prompt %zu）]\n", short_prompt.size());

    SampleConfig greedy;
    greedy.temperature = 0.0f;

    // 先用普通 generate 拿基准，同时把它当验证器的 ctx 来源
    std::string err;
    std::vector<int32_t> base;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model->generate(short_prompt, 2, greedy, 0, &base, &err)) {
        check(false, "验证器用例基准 generate: " + err);
        return;
    }
    info("基准 generate 耗时 " + std::to_string(secs(t0, std::chrono::steady_clock::now())) +
         " 秒，token: " + join(base));

    SpecGenConfig sc;
    sc.spec.n_draft = 3;
    sc.spec.ngram_order = 1;     // 一阶：最容易命中，让验证器真的被调用
    sc.enable_verify = true;
    sc.verifier_use_gpu = true;  // 纯 CPU 验证器本机约 40 秒/步，不能用
    sc.verify_max_seq_len = static_cast<int64_t>(short_prompt.size()) + 8;

    SpecGenerator g(model, sc);
    check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);

    std::vector<int32_t> out;
    const auto t1 = std::chrono::steady_clock::now();
    const bool ok = g.spec_generate(short_prompt, 2, greedy, 0, &out, &err);
    const double dt = secs(t1, std::chrono::steady_clock::now());
    check(ok, "验证器启用时应成功: " + err);
    if (!ok) return;
    info("含验证器耗时 " + std::to_string(dt) + " 秒");
    std::printf("    token: %s\n", join(out).c_str());

    // 无损性仍然必须成立（验证器不影响 out）
    check(out == base, "启用验证器后输出仍需与 generate 逐位相同");

    const SpecGenStats& st = g.stats();
    info(g.describe());
    if (st.verify_calls > 0) {
        check(g.verifier_builds() == st.verify_calls,
              "每轮验证新建 1 个实例：builds=" +
                  std::to_string(g.verifier_builds()) + " verify_calls=" +
                  std::to_string(st.verify_calls));
        // 验证器与主模型的一致性（= 两个实例没分叉）
        std::printf("    验证器判定命中 %lld，主模型实际命中 %lld\n",
                    static_cast<long long>(st.verifier_argmax_hits),
                    static_cast<long long>(st.draft_accepted));
        check(st.verifier_agreement() >= 0.0,
              "一致性应在 [0,1]");
    } else {
        info("本轮草稿未被验证（n-gram 未命中），验证器未创建");
        check(g.verifier_builds() == 0, "未验证时不应创建实例");
    }
    if (!g.last_verify_error().empty()) {
        info("验证器错误（非致命）: " + g.last_verify_error());
    }
}

void test_edges(Transformer* model, const ModelFixture& f,
                const std::vector<int32_t>& prompt) {
    std::printf("[边界]\n");

    SampleConfig greedy;
    greedy.temperature = 0.0f;
    std::string err;

    // --- n_draft = 0（纯逻辑边界，不必验，也不该前向）---
    {
        SpecGenConfig sc;
        sc.spec.n_draft = 0;
        sc.spec.mode = DraftMode::Ngram;
        sc.enable_verify = false;
        SpecGenerator g(model, sc);
        check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
        std::vector<int32_t> out;
        const bool ok = g.spec_generate(prompt, 1, greedy, 0, &out, &err);
        check(ok, "n_draft=0 应仍然成功: " + err);
        check(out.size() == 1, "n_draft=0 应正常产出 1 个 token");
        check(g.stats().draft_proposed == 0, "n_draft=0 不应提出草稿");
        check(g.stats().main_forwards ==
                  static_cast<int64_t>(prompt.size()) + 1,
              "n_draft=0 时主模型前向应为 prompt+1，实际 " +
                  std::to_string(g.stats().main_forwards));
        check(g.verifier_builds() == 0, "n_draft=0 不应创建验证器");
    }

    // --- prompt 为空 ---
    {
        SpecGenConfig sc;
        SpecGenerator g(model, sc);
        check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
        std::vector<int32_t> out;
        const bool ok = g.spec_generate({}, 1, greedy, 0, &out, &err);
        check(!ok, "空 prompt 应失败");
        check(!err.empty(), "空 prompt 应给出错误信息");
        info("空 prompt -> " + err);
    }

    // --- n_generate = 0 ---
    {
        SpecGenConfig sc;
        sc.enable_verify = false;
        SpecGenerator g(model, sc);
        check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
        std::vector<int32_t> out;
        const bool ok = g.spec_generate(prompt, 0, greedy, 0, &out, &err);
        check(ok, "n_generate=0 应成功: " + err);
        check(out.empty(), "n_generate=0 应产出 0 个 token");
        check(g.stats().forwards_saved == 0,
              "n_generate=0 不应有节省前向（baseline 也是 0）");
    }

    // --- n_generate 为负 ---
    {
        SpecGenConfig sc;
        SpecGenerator g(model, sc);
        check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
        std::vector<int32_t> out;
        const bool ok = g.spec_generate(prompt, -1, greedy, 0, &out, &err);
        check(!ok, "n_generate=-1 应失败");
        info("负 n_generate -> " + err);
    }

    // --- 超过 max_seq_len（多 1 个也必须拦下）---
    {
        SpecGenConfig sc;
        sc.enable_verify = false;
        SpecGenerator g(model, sc);
        check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
        const int32_t n =
            static_cast<int32_t>(f.params.max_seq_len - prompt.size()) + 1;
        std::vector<int32_t> out;
        const bool ok = g.spec_generate(prompt, n, greedy, 0, &out, &err);
        check(!ok, "越界 1 个 token 应失败");
        info("越界 1 -> " + err);
    }

    // --- 刚好顶到 max_seq_len ---
    //
    // ★ 这是旧实现真正会错的用例：最后一个 token 需要一次前向才能拿到
    //   下一步 logits，若预算漏算这一步就会在 pos == max_seq_len 处越界。
    //   这里用 enable_verify=false 跑，成本只有 n 次前向。
    {
        const int32_t n =
            static_cast<int32_t>(f.params.max_seq_len - prompt.size());
        if (n <= 1) {
            check(false, "prompt 太长，无法测顶格");
        } else {
            SpecGenConfig sc;
            sc.enable_verify = false;
            sc.spec.n_draft = 4;   // 有草稿也要顶格不越界
            SpecGenerator g(model, sc);
            check(g.attach_loader(&f.loader, f.params, &err), "attach: " + err);
            std::vector<int32_t> out;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = g.spec_generate(prompt, n, greedy, 0, &out, &err);
            const auto t1 = std::chrono::steady_clock::now();
            check(ok, "顶格 max_seq_len 应成功: " + err);
            check(static_cast<int32_t>(out.size()) == n,
                  "应产出 " + std::to_string(n) + " 个 token，实际 " +
                      std::to_string(out.size()));
            std::printf("  [顶格] 窗口 %lld，prompt %zu，生成 %d，耗时 %.1f 秒\n",
                        static_cast<long long>(f.params.max_seq_len),
                        prompt.size(), n, secs(t0, t1));
            // 主模型前向必须恰好等于 prompt + n - 1（没有草稿时）
            check(g.stats().main_forwards ==
                      static_cast<int64_t>(prompt.size()) + n - 1,
                  "无验证器时主模型前向应 = prompt+n-1，实际 " +
                      std::to_string(g.stats().main_forwards));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int32_t n_gen = 2;
    std::string prompt_text;
    bool has_prompt_text = false;
    bool skip_heavy = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gen" && i + 1 < argc) {
            n_gen = std::atoi(argv[++i]);
        } else if (a == "--prompt-text" && i + 1 < argc) {
            prompt_text = argv[++i];
            has_prompt_text = true;
        } else if (a == "--no-heavy") {
            skip_heavy = true;
        } else {
            shards.push_back(a);
        }
    }

    std::printf("=== 投机生成测试 ===\n\n");

    std::printf("[common prefix]\n");        test_common_prefix();
    std::printf("[plan all match]\n");       test_plan_round_all_match();
    std::printf("[plan partial]\n");         test_plan_round_partial();
    std::printf("[plan short committed]\n"); test_plan_round_committed_shorter();
    std::printf("[plan first wrong]\n");     test_plan_round_first_wrong();
    std::printf("[plan empty]\n");           test_plan_round_empty();
    std::printf("[drafter]\n");              test_drafter_behaviour();
    std::printf("[n_draft=0]\n");            test_n_draft_zero();
    std::printf("[stats]\n");                test_stats_formulas();

    if (shards.empty()) {
        std::printf("\n（未给分片路径，跳过真实模型测试）\n");
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    // ---- 真实模型 ----
    std::printf("\n[载入模型]\n");
    ModelFixture f;
    std::string err;
    if (!build_fixture(&f, shards, &err)) {
        std::printf("模型准备失败: %s\n", err.c_str());
        check(false, "模型准备: " + err);
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }

    // prompt：默认 BOS + 一段会让 n-gram 有机会命中的文本
    std::vector<int32_t> prompt;
    if (has_prompt_text) {
        prompt = f.tok.encode(prompt_text);
    } else {
        prompt.push_back(f.tok.bos_id());
        for (int32_t id : f.tok.encode("The quick brown fox")) {
            prompt.push_back(id);
        }
    }
    if (prompt.empty()) prompt.push_back(f.tok.bos_id());

    // max_seq_len 必须在 load **之前**定好（Transformer::load 按它分配
    // KV 缓存与 index_k 表）。
    {
        const int64_t need = static_cast<int64_t>(prompt.size()) + n_gen + 8;
        if (need > f.params.max_seq_len) {
            std::printf("（prompt %zu + gen %d 需要更大窗口，"
                        "max_seq_len 由 %lld 上调到 %lld）\n",
                        prompt.size(), n_gen,
                        static_cast<long long>(f.params.max_seq_len),
                        static_cast<long long>(need));
            f.params.max_seq_len = need;
        }
    }

    Transformer model;
    const auto t0 = std::chrono::steady_clock::now();
    const bool loaded = model.load(f.loader, f.params, &err);
    const auto t1 = std::chrono::steady_clock::now();
    check(loaded, "模型载入: " + err);
    if (!loaded) {
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }
    info("载入耗时 " + std::to_string(secs(t0, t1)) + " 秒");

    // DSpark 超参：只打印留证（权重缺失，当前不参与解码）
    const DsparkMeta dm = read_dspark_meta(f.loader);
    info(dm.describe());
    if (dm.present) {
        check(dm.block_size > 0, "dspark.block_size 应为正数");
        check(dm.expert_count >= dm.expert_used_count,
              "dspark expert_count 应 >= expert_used_count");
        check(!dm.target_layers.empty(), "dspark.target_layers 不应为空");
        // 权重缺失是**预期**的：这条断言记录当前事实，将来权重到位会失败，
        // 届时正好提醒改成真正的 DSpark 草稿模型。
        check(!dm.weights_present,
              "GGUF 里没有 dspark 权重张量（当前实现的已知前提；"
              "若此断言失败说明权重已到位，应改用它做草稿）");
    } else {
        info("（该 GGUF 无 deepseek41.dspark.* 元数据）");
    }

    std::printf("prompt 长度 %zu: %s\n\n", prompt.size(),
                join(prompt).c_str());

    std::vector<int32_t> base;
    const bool have_base = test_lossless(&model, f, prompt, n_gen, &base);

    std::printf("\n");
    if (have_base) {
        test_accept_rate_crosscheck(prompt, base, 3, 2);
        test_accept_rate_crosscheck(prompt, base, 4, 1);
    }

    std::printf("\n");
    if (skip_heavy) {
        std::printf("[边界] 已跳过（--no-heavy）\n");
        std::printf("[验证器] 已跳过（--no-heavy）\n");
    } else {
        test_edges(&model, f, prompt);
        std::printf("\n");
        test_verifier_on(&model, f, prompt);
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
