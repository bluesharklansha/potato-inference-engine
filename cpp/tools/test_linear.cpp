// ============================================================================
// test_linear.cpp -- Linear / Embedding / LM Head 自检
//
// 用法：dsv41_linear_test <part1> <part2> [part3 ...]
//
// 用真实 GGUF 的权重验证：
//   1. 张量形状与类型符合预期
//   2. matvec 与「手工解压 + 朴素点积」一致
//   3. embedding 查表取到正确的行
//   4. LM head 的 subset 与 full 一致
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool near(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

/// 独立实现一遍「逐行解压 + 点积」，用于和 matvec_quant 对拍。
///
/// 刻意不复用 dequant_row / matvec_quant，直接用 dequant_by_type。
std::vector<float> reference_matvec(const QuantWeight& w,
                                    const std::vector<float>& x) {
    std::vector<float> y(static_cast<size_t>(w.n_out), 0.0f);
    std::vector<float> row(static_cast<size_t>(w.n_in));
    const int64_t rb = w.row_bytes();
    for (int64_t o = 0; o < w.n_out; ++o) {
        const uint8_t* p = w.data + o * rb;
        dequant_by_type(w.type_id, p, row.data(),
                        static_cast<int32_t>(w.n_in));
        double acc = 0.0;
        for (int64_t i = 0; i < w.n_in; ++i) {
            acc += static_cast<double>(row[static_cast<size_t>(i)]) *
                   static_cast<double>(x[static_cast<size_t>(i)]);
        }
        y[static_cast<size_t>(o)] = static_cast<float>(acc);
    }
    return y;
}

void test_shape(const GgufLoader& loader) {
    // ---- attn_q_a: (5120, 1280) Q6_K ----
    QuantWeight w;
    check(weight_by_name(loader, "blk.0.attn_q_a.weight", &w),
          "应能找到 blk.0.attn_q_a.weight");
    if (w.valid()) {
        check(w.n_in == 5120, "attn_q_a n_in 应为 5120，实际 " +
                                  std::to_string(w.n_in));
        check(w.n_out == 1280, "attn_q_a n_out 应为 1280，实际 " +
                                   std::to_string(w.n_out));
        check(w.type_id == 14, "attn_q_a 应为 Q6_K(14)");
        // Q6_K: 256 元素 / 210 字节
        check(w.row_bytes() == 5120 / 256 * 210,
              "attn_q_a 单行字节数不符，实际 " + std::to_string(w.row_bytes()));
        std::printf("  attn_q_a  %lld x %lld  单行 %lld B\n",
                    static_cast<long long>(w.n_in),
                    static_cast<long long>(w.n_out),
                    static_cast<long long>(w.row_bytes()));
    }

    // ---- attn_q_b: (1280, 32768) ----
    check(weight_by_name(loader, "blk.0.attn_q_b.weight", &w),
          "应能找到 attn_q_b");
    if (w.valid()) {
        check(w.n_in == 1280 && w.n_out == 32768,
              "attn_q_b 应为 1280 -> 32768");
        check(w.n_out == 64 * 512, "attn_q_b 输出应为 64 头 x 512");
    }

    // ---- attn_kv: (5120, 512) ----
    check(weight_by_name(loader, "blk.0.attn_kv.weight", &w),
          "应能找到 attn_kv");
    if (w.valid()) {
        check(w.n_in == 5120 && w.n_out == 512,
              "attn_kv 应为 5120 -> 512（单头 KV）");
    }

    // ---- attn_output_a: (4096, 8192) ----
    check(weight_by_name(loader, "blk.0.attn_output_a.weight", &w),
          "应能找到 attn_output_a");
    if (w.valid()) {
        check(w.n_in == 4096 && w.n_out == 8192,
              "attn_output_a 应为 4096 -> 8192");
        // 8 组，每组 512 输入 -> 1024 输出
        check(w.n_in == 8 * 512, "attn_output_a 输入应为 8组x512");
        check(w.n_out == 8 * 1024, "attn_output_a 输出应为 8组x1024");
    }

    // ---- ffn_gate_inp: (5120, 384) F32 ----
    check(weight_by_name(loader, "blk.0.ffn_gate_inp.weight", &w),
          "应能找到 ffn_gate_inp");
    if (w.valid()) {
        check(w.n_in == 5120 && w.n_out == 384, "gate_inp 应为 5120 -> 384");
        check(w.type_id == 0, "gate_inp 应为 F32(0)");
    }

    // ---- 共享专家: (5120, 2304) ----
    check(weight_by_name(loader, "blk.0.ffn_gate_shexp.weight", &w),
          "应能找到共享专家 gate");
    if (w.valid()) {
        check(w.n_in == 5120 && w.n_out == 2304,
              "共享专家 gate 应为 5120 -> 2304");
    }

    // ---- 路由专家（3 维，取第 0 片）----
    check(weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &w, 0),
          "应能找到路由专家 gate 的第 0 片");
    if (w.valid()) {
        check(w.n_in == 5120 && w.n_out == 2304,
              "单专家 gate 应为 5120 -> 2304");
        check(w.type_id == 19, "路由专家应为 IQ1_S(19)");
        // 单专家单张量 = 2304 * 5120 / 256 * 50 = 2,304,000
        check(w.total_bytes() == 2304000,
              "单专家 gate 字节应为 2,304,000，实际 " +
                  std::to_string(w.total_bytes()));
    }

    // 第 383 片应与第 0 片不同（指针偏移）
    QuantWeight w383;
    if (weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &w383, 383)) {
        check(w383.data != w.data, "第 383 片应与第 0 片数据不同");
        const int64_t diff = w383.data - w.data;
        check(diff == 383LL * 2304000,
              "第 383 片偏移应为 383 * 2304000，实际 " + std::to_string(diff));
    }

    // ---- hc_attn_fn: (20480, 24) ----
    check(weight_by_name(loader, "blk.0.hc_attn_fn.weight", &w),
          "应能找到 hc_attn_fn");
    if (w.valid()) {
        check(w.n_in == 20480, "hc_attn_fn n_in 应为 20480 (=hc_mult*dim)");
        check(w.n_out == 24, "hc_attn_fn n_out 应为 24 (=mix_size)");
    }
}

void test_matvec(const GgufLoader& loader) {
    QuantWeight w;
    if (!weight_by_name(loader, "blk.0.attn_kv.weight", &w)) {
        check(false, "取 attn_kv 失败");
        return;
    }

    // 输入向量用确定性伪随机，避免全零
    std::vector<float> x(static_cast<size_t>(w.n_in));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(((i * 37) % 101) - 50) * 0.01f;
    }

    std::vector<float> y_fast(static_cast<size_t>(w.n_out), 0.0f);
    std::vector<float> scratch;
    check(matvec_quant(w, x.data(), y_fast.data(), &scratch),
          "matvec_quant 应成功");

    std::vector<float> y_ref = reference_matvec(w, x);

    // 两者算法完全相同，应逐位一致
    int diff = 0;
    for (size_t i = 0; i < y_fast.size(); ++i) {
        if (std::memcmp(&y_fast[i], &y_ref[i], 4) != 0) {
            if (diff < 3) {
                std::printf("    bit-diff @%zu: %g vs %g\n", i, y_fast[i],
                            y_ref[i]);
            }
            ++diff;
        }
    }
    check(diff == 0, "matvec 与参考不符，失配 " + std::to_string(diff));

    // 结果应有限且不全为零
    bool finite = true, nonzero = false;
    for (float v : y_fast) {
        if (!std::isfinite(v)) finite = false;
        if (std::fabs(v) > 1e-8f) nonzero = true;
    }
    check(finite, "matvec 输出含非有限值");
    check(nonzero, "matvec 输出全为零（可疑）");
}

void test_embedding(const GgufLoader& loader) {
    QuantWeight emb;
    if (!weight_by_name(loader, "token_embd.weight", &emb)) {
        check(false, "取 token_embd 失败");
        return;
    }
    check(emb.n_in == 5120, "token_embd dim 应为 5120");
    check(emb.n_out == 129280, "token_embd vocab 应为 129280");

    std::vector<float> a(5120, 0.0f), b(5120, 0.0f), scratch;
    check(embedding_lookup(emb, 0, a.data(), &scratch), "查 token 0 失败");
    check(embedding_lookup(emb, 1, b.data(), &scratch), "查 token 1 失败");

    // 不同 token 的嵌入应不同
    bool same = true;
    for (int i = 0; i < 5120; ++i) {
        if (std::memcmp(&a[static_cast<size_t>(i)],
                        &b[static_cast<size_t>(i)], 4) != 0) same = false;
    }
    check(!same, "token 0 与 token 1 的嵌入不应相同");

    // 越界应失败
    check(!embedding_lookup(emb, -1, a.data(), &scratch), "负 token 应失败");
    check(!embedding_lookup(emb, 999999, a.data(), &scratch),
          "越界 token 应失败");

    // 嵌入值应有合理量级（不是 0，也不是天文数字）
    double ss = 0;
    for (float v : a) ss += static_cast<double>(v) * v;
    const double rms = std::sqrt(ss / 5120);
    std::printf("  token0 嵌入 RMS = %.4f\n", rms);
    check(rms > 1e-4 && rms < 100.0, "嵌入 RMS 应在合理范围，实际 " +
                                        std::to_string(rms));
}

void test_lm_head_subset(const GgufLoader& loader) {
    QuantWeight head;
    if (!weight_by_name(loader, "output.weight", &head)) {
        check(false, "取 output.weight 失败");
        return;
    }
    check(head.n_in == 5120, "output dim 应为 5120");
    check(head.n_out == 129280, "output vocab 应为 129280");

    // 任意 hidden
    std::vector<float> hidden(5120);
    for (int i = 0; i < 5120; ++i) {
        hidden[static_cast<size_t>(i)] =
            static_cast<float>(((i * 13) % 71) - 35) * 0.02f;
    }

    // 只算 5 个 token 的 logits
    const int32_t ids[5] = {0, 1, 100, 50000, 129279};
    std::vector<float> sub(5, 0.0f);
    std::vector<float> scratch;
    check(lm_head_subset(head, hidden.data(), ids, 5, sub.data(), &scratch),
          "lm_head_subset 应成功");

    // 逐个用 dequant_row + 手算验证
    std::vector<float> row(5120);
    int bad = 0;
    for (int k = 0; k < 5; ++k) {
        check(dequant_row(head, ids[k], row.data()), "dequant_row 失败");
        double acc = 0.0;
        for (int i = 0; i < 5120; ++i) {
            acc += static_cast<double>(row[static_cast<size_t>(i)]) *
                   static_cast<double>(hidden[static_cast<size_t>(i)]);
        }
        const float want = static_cast<float>(acc);
        if (!near(sub[static_cast<size_t>(k)], want, 1e-5f)) {
            if (bad < 3) {
                std::printf("    id %d: got %g want %g\n", ids[k],
                            sub[static_cast<size_t>(k)], want);
            }
            ++bad;
        }
    }
    check(bad == 0, "lm_head_subset 与手算不符 " + std::to_string(bad) + " 项");

    // 不同 token 的 logits 应不同
    bool all_same = true;
    for (int k = 1; k < 5; ++k) {
        if (std::memcmp(&sub[0], &sub[static_cast<size_t>(k)], 4) != 0)
            all_same = false;
    }
    check(!all_same, "不同 token 的 logits 不应相同");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part1.gguf> [part2 ...]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    std::printf("=== Linear / Embedding / Head 自检 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("[shapes]\n");       test_shape(loader);
    std::printf("[matvec]\n");       test_matvec(loader);
    std::printf("[embedding]\n");    test_embedding(loader);
    std::printf("[lm head]\n");      test_lm_head_subset(loader);

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
