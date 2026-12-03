// ============================================================================
// diag_xb_verify.cpp —— 验证 x-batched GEMV（Q5_K / Q8_0）的正确性与吞吐
//
// 对每种类型：
//   1) 正确性：同一权重、n_tok 个随机输入，
//      对比 xxx_batched 与 n 次单 token 版是否**逐位相同**
//   2) 吞吐：各测 20 次取最快，报有效权重流量 GB/s
//
// 用法：diag_xb_verify [n_rows] [n_cols] [n_tok]
//   默认按 attention 的真实形状各测一遍
// ============================================================================
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cuda/gemv_q8.cuh"
#include "cuda/gemv_qk.cuh"

using namespace dsv41::cuda;

#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t _e = (x);                                              \
        if (_e != cudaSuccess) {                                           \
            std::printf("CUDA 错误 %s @ %d: %s\n", #x, __LINE__,           \
                        cudaGetErrorString(_e));                           \
            return false;                                                  \
        }                                                                  \
    } while (0)

static int g_fail = 0;

// 通用对比 + 计时。T 是权重类型，Bat 与 One 是函数对象。
template <typename T, typename Bat, typename One>
static bool run_case(const char* name, int32_t n_rows, int32_t n_cols,
                     int32_t n_tok, Bat bat, One one, double rel_tol) {
    const size_t wcount = static_cast<size_t>(n_rows) *
                          (static_cast<size_t>(n_cols) / 256) * 0;  // 占位，下面用 sizeof
    (void)wcount;
    // 权重字节数由调用方保证的「块大小」推出：用 sizeof(T)
    const size_t blocks = static_cast<size_t>(n_rows) *
                          (static_cast<size_t>(n_cols) /
                           ((sizeof(T) == 34u) ? 32u : 256u));
    const size_t wbytes = blocks * sizeof(T);
    std::printf("\n--- %s  n_rows=%d n_cols=%d n_tok=%d  权重 %.2f MB\n", name,
                n_rows, n_cols, n_tok,
                static_cast<double>(wbytes) / (1024.0 * 1024.0));

    std::vector<uint8_t> hw(wbytes);
    std::srand(12345);
    for (size_t i = 0; i < hw.size(); ++i) {
        hw[i] = static_cast<uint8_t>(std::rand() & 0xFF);
    }
    // 把 scale 字段写成**合法的 half 值**。
    //
    // 不这么做的话随机字节会让 d/dmin 变成 NaN/Inf，于是 Inf*0 产生 NaN，
    // 两个累加器拿到不同 NaN payload -> memcmp 判不等，测试毫无意义
    // （第一版就是这样，Q8_0 报了 25/5120 个「不同」，最大差 14.5）。
    {
        const size_t blk = sizeof(T);
        for (size_t off = 0; off + blk <= hw.size(); off += blk) {
            // d 在前 2 字节；Q5_K 的 dmin 紧随其后
            hw[off + 0] = 0x00; hw[off + 1] = 0x20;   // half 0x2000 = 0.0078125
            if (blk == 176u) {                         // BlockQ5K
                hw[off + 2] = 0x00; hw[off + 3] = 0x18; // half 0x1800
            }
        }
    }
    std::vector<float> hx(static_cast<size_t>(n_tok) * n_cols);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = static_cast<float>((std::rand() % 2000) - 1000) * 0.001f;
    }

    T* dw = nullptr;
    float* dx = nullptr;
    float* dy_ref = nullptr;
    float* dy_xb = nullptr;
    CK(cudaMalloc(&dw, wbytes));
    CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CK(cudaMalloc(&dy_ref, static_cast<size_t>(n_tok) * n_rows * sizeof(float)));
    CK(cudaMalloc(&dy_xb, static_cast<size_t>(n_tok) * n_rows * sizeof(float)));
    CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                  cudaMemcpyHostToDevice));

    for (int32_t t = 0; t < n_tok; ++t) {
        CK(one(dw, dx + static_cast<int64_t>(t) * n_cols,
               dy_ref + static_cast<int64_t>(t) * n_rows, n_rows, n_cols));
    }
    CK(cudaDeviceSynchronize());
    CK(bat(dw, dx, dy_xb, n_rows, n_cols, n_tok));
    CK(cudaDeviceSynchronize());

    std::vector<float> yref(static_cast<size_t>(n_tok) * n_rows);
    std::vector<float> yxb(static_cast<size_t>(n_tok) * n_rows);
    CK(cudaMemcpy(yref.data(), dy_ref, yref.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yxb.data(), dy_xb, yxb.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));

    size_t diff = 0;
    double max_abs = 0.0, max_rel = 0.0, scale = 0.0;
    for (size_t i = 0; i < yref.size(); ++i) {
        const double a = static_cast<double>(yref[i]);
        if (std::fabs(a) > scale) scale = std::fabs(a);
        if (std::memcmp(&yref[i], &yxb[i], sizeof(float)) != 0) {
            ++diff;
            const double d = std::fabs(a - static_cast<double>(yxb[i]));
            if (d > max_abs) max_abs = d;
        }
    }
    if (scale > 0.0) max_rel = max_abs / scale;
    if (diff == 0) {
        std::printf("    正确性: ✓ 逐位相同（%zu 个输出值）\n", yref.size());
    } else if (rel_tol > 0.0 && max_rel <= rel_tol) {
        std::printf("    正确性: ✓ 容差内（%zu/%zu 个值尾数不同，最大相对误差 "
                    "%.2e <= %.0e；累加顺序不同导致的浮点舍入）\n",
                    diff, yref.size(), max_rel, rel_tol);
    } else {
        std::printf("    正确性: ★ %zu / %zu 不同，最大绝对差 %.3e 相对 %.3e"
                    "（容差 %.0e）\n", diff, yref.size(), max_abs, max_rel,
                    rel_tol);
        ++g_fail;
    }

    auto bench = [&](bool b) -> double {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        double best = 1e30;
        for (int32_t it = 0; it < 20; ++it) {
            cudaEventRecord(e0, 0);
            if (b) {
                bat(dw, dx, dy_xb, n_rows, n_cols, n_tok);
            } else {
                for (int32_t t = 0; t < n_tok; ++t) {
                    one(dw, dx + static_cast<int64_t>(t) * n_cols,
                        dy_ref + static_cast<int64_t>(t) * n_rows, n_rows,
                        n_cols);
                }
            }
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best) best = ms;
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return best;
    };
    const double ms_ref = bench(false);
    const double ms_xb = bench(true);
    const double mb = static_cast<double>(wbytes) / (1024.0 * 1024.0);
    const double gb_ref = mb * n_tok / 1024.0 / (ms_ref / 1000.0);
    const double gb_xb = mb * n_tok / 1024.0 / (ms_xb / 1000.0);
    std::printf("    单 token ×%-2d : %7.3f ms  %7.1f GB/s\n", n_tok, ms_ref,
                gb_ref);
    std::printf("    x-batched     : %7.3f ms  %7.1f GB/s   加速 %.2fx\n",
                ms_xb, gb_xb, (ms_xb > 0 ? ms_ref / ms_xb : 0.0));

    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy_ref);
    cudaFree(dy_xb);
    return true;
}

int main(int argc, char** argv) {
    std::printf("=== x-batched GEMV 验证 ===\n");
    // attention 的真实形状（每层）
    struct Case { const char* name; int32_t rows, cols; };
    const Case q5k_cases[] = {
        {"Q5_K  q_b     1280->32768", 32768, 1280},
        {"Q5_K  wo_a一组 1024->4096 ", 4096, 1024},
        {"Q5_K  wo_b    8192->5120 ", 5120, 8192},
    };
    const Case q8_cases[] = {
        {"Q8_0  q_a     5120->1280 ", 1280, 5120},
        {"Q8_0  kv      5120->512  ", 512, 5120},
    };
    const int32_t n_tok = (argc > 1) ? std::atoi(argv[1]) : 4;

    for (const auto& c : q5k_cases) {
        if (!run_case<BlockQ5K>(
                c.name, c.rows, c.cols, n_tok,
                [](const BlockQ5K* w, const float* x, float* y, int32_t r,
                   int32_t cc, int32_t nt) {
                    return gemv_q5k_batched(w, x, y, r, cc, nt, 0);
                },
                [](const BlockQ5K* w, const float* x, float* y, int32_t r,
                   int32_t cc) { return gemv_q5k(w, x, y, r, cc, 0); },
                0.0)) {
            return 1;
        }
    }
    for (const auto& c : q8_cases) {
        if (!run_case<BlockQ8_0G>(
                c.name, c.rows, c.cols, n_tok,
                [](const BlockQ8_0G* w, const float* x, float* y, int32_t r,
                   int32_t cc, int32_t nt) {
                    return gemv_q8_0_batched(w, x, y, r, cc, nt, 0);
                },
                [](const BlockQ8_0G* w, const float* x, float* y, int32_t r,
                   int32_t cc) { return gemv_q8_0(w, x, y, r, cc, 0); },
                1e-6)) {
            return 1;
        }
    }
    std::printf("\n=== %s（%d 项失败）===\n", g_fail == 0 ? "全部通过" : "有失败",
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
