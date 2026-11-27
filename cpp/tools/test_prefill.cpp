// ============================================================================
// test_prefill.cpp -- 批量 prefill 原语自检
//
// 用法：dsv41_prefill_test <part2.gguf>
//
// 核心验证：matmul_quant（批量）与逐 token matvec_quant 必须逐位一致。
// 这保证批量路径不会引入数值差异。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"
#include "ops.hpp"
#include "prefill.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void test_matmul_matches_matvec(const GgufLoader& loader) {
    QuantWeight w;
    if (!weight_by_name(loader, "blk.0.attn_kv.weight", &w)) {
        check(false, "取 attn_kv 失败");
        return;
    }

    const int32_t B = 4;
    std::vector<float> x(static_cast<size_t>(B) * w.n_in);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i * 37) % 101 - 50) * 0.01f;
    }

    std::vector<float> y_batch(static_cast<size_t>(B) * w.n_out, 0.0f);
    std::vector<float> scratch;
    check(matmul_quant(w, x.data(), B, y_batch.data(), &scratch),
          "matmul_quant 应成功");

    // 逐 token 用 matvec_quant
    std::vector<float> y_ref(static_cast<size_t>(B) * w.n_out, 0.0f);
    std::vector<float> sc2;
    for (int32_t b = 0; b < B; ++b) {
        check(matvec_quant(w, x.data() + static_cast<int64_t>(b) * w.n_in,
                           y_ref.data() + static_cast<int64_t>(b) * w.n_out,
                           &sc2),
              "matvec_quant 第 " + std::to_string(b) + " 个应成功");
    }

    int diff = 0;
    for (size_t i = 0; i < y_batch.size(); ++i) {
        if (std::memcmp(&y_batch[i], &y_ref[i], 4) != 0) {
            if (diff < 3) {
                std::printf("    bit-diff @%zu: %.9g vs %.9g\n", i,
                            y_batch[i], y_ref[i]);
            }
            ++diff;
        }
    }
    check(diff == 0, "批量与逐个应逐位一致，失配 " + std::to_string(diff));
    if (diff == 0) std::printf("  B=%d 逐位一致 ✓\n", B);
}

void test_matmul_batch_sizes(const GgufLoader& loader) {
    QuantWeight w;
    if (!weight_by_name(loader, "blk.0.ffn_gate_shexp.weight", &w)) return;

    for (int32_t B : {1, 2, 3, 8}) {
        std::vector<float> x(static_cast<size_t>(B) * w.n_in);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>((i * 13) % 71 - 35) * 0.02f;
        }
        std::vector<float> y(static_cast<size_t>(B) * w.n_out, 0.0f);
        std::vector<float> scratch;
        const bool ok = matmul_quant(w, x.data(), B, y.data(), &scratch);
        check(ok, "B=" + std::to_string(B) + " 应成功");

        bool finite = true;
        for (float v : y) if (!std::isfinite(v)) finite = false;
        check(finite, "B=" + std::to_string(B) + " 输出应有限");
    }
}

void test_rms_norm_batch() {
    const int32_t B = 3, n = 64;
    std::vector<float> x(static_cast<size_t>(B) * n);
    std::vector<float> wgt(static_cast<size_t>(n));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i * 7) % 31 - 15) * 0.1f;
    }
    for (int32_t i = 0; i < n; ++i) {
        wgt[static_cast<size_t>(i)] = 1.0f + static_cast<float>(i % 5) * 0.1f;
    }

    std::vector<float> y(static_cast<size_t>(B) * n, 0.0f);
    rms_norm_batch(x.data(), wgt.data(), y.data(), B, n, 1e-20f);

    // 与逐个 rms_norm 比对
    std::vector<float> ref(static_cast<size_t>(B) * n, 0.0f);
    for (int32_t b = 0; b < B; ++b) {
        rms_norm(x.data() + static_cast<int64_t>(b) * n, wgt.data(),
                 ref.data() + static_cast<int64_t>(b) * n, n, 1e-20f);
    }
    int diff = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (std::memcmp(&y[i], &ref[i], 4) != 0) ++diff;
    }
    check(diff == 0, "rms_norm_batch 应与逐个一致，失配 " +
                         std::to_string(diff));
}

void test_swiglu_batch() {
    const int32_t n = 128;
    std::vector<float> g(static_cast<size_t>(n)), u(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        g[static_cast<size_t>(i)] = static_cast<float>(i % 17) * 0.3f - 2.0f;
        u[static_cast<size_t>(i)] = static_cast<float>(i % 11) * 0.2f + 0.5f;
    }

    std::vector<float> y(static_cast<size_t>(n), 0.0f);
    std::vector<float> ref(static_cast<size_t>(n), 0.0f);
    swiglu_batch(g.data(), u.data(), y.data(), n, 10.0f);
    swiglu(g.data(), u.data(), ref.data(), n, 10.0f);

    int diff = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::memcmp(&y[static_cast<size_t>(i)],
                        &ref[static_cast<size_t>(i)], 4) != 0) ++diff;
    }
    check(diff == 0, "swiglu_batch 应与逐个一致，失配 " +
                         std::to_string(diff));

    // clamp 应生效：gate 很大时结果被限幅
    std::vector<float> big(static_cast<size_t>(n), 100.0f);
    std::vector<float> one(static_cast<size_t>(n), 1.0f);
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    swiglu(big.data(), one.data(), out.data(), n, 10.0f);
    // silu(10) * 1 ≈ 10
    check(out[0] < 11.0f, "clamp=10 时输出应约 10，实际 " +
                              std::to_string(out[0]));
}

void test_axpy() {
    const int32_t n = 100;
    std::vector<float> acc(static_cast<size_t>(n), 1.0f);
    std::vector<float> v(static_cast<size_t>(n), 2.0f);
    axpy_batch(acc.data(), v.data(), 0.5f, n);
    bool ok = true;
    for (float x : acc) if (std::fabs(x - 2.0f) > 1e-6f) ok = false;
    check(ok, "axpy: 1 + 0.5*2 = 2");
}

void test_error_paths() {
    QuantWeight bad;   // 无效
    std::vector<float> x(10, 0.0f), y(10, 0.0f), scratch;
    check(!matmul_quant(bad, x.data(), 1, y.data(), &scratch),
          "无效权重应失败");
    check(!matmul_quant(bad, nullptr, 1, y.data(), &scratch), "空输入应失败");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part2.gguf>\n", argv[0]);
        return 2;
    }
    std::printf("=== 批量 prefill 原语自检 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1]}, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("[matmul vs matvec]\n");  test_matmul_matches_matvec(loader);
    std::printf("[batch sizes]\n");       test_matmul_batch_sizes(loader);
    std::printf("[rms norm]\n");          test_rms_norm_batch();
    std::printf("[swiglu]\n");            test_swiglu_batch();
    std::printf("[axpy]\n");              test_axpy();
    std::printf("[error paths]\n");       test_error_paths();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
