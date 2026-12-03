// 验证：共享专家 814ms 是争用还是别的
//
// 复现真实场景：先跑 6 次 ExpertStream（路由专家），再跑共享专家。
// 对比：单独跑共享专家。
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda/gemv_iq2.cuh"
#include "cuda/gemv_qk.cuh"
#include "cuda/iq1s.cuh"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"

using namespace dsv41;

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3]}, &err)) return 1;

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("GPU: %s\n", err.c_str());
        return 1;
    }

    // 共享专家（Q6_K）
    const GpuTensor* sg = store.ensure(loader, "blk.0.ffn_gate_shexp.weight", nullptr);
    const GpuTensor* su = store.ensure(loader, "blk.0.ffn_up_shexp.weight", nullptr);
    const GpuTensor* sd = store.ensure(loader, "blk.0.ffn_down_shexp.weight", nullptr);
    if (!sg || !su || !sd) {
        std::printf("共享专家未挂载\n");
        return 1;
    }

    // 路由专家（IQ1_S，但整张量太大，只取 1 个专家的字节）
    const GpuTensor* rg = store.ensure(loader, "blk.0.ffn_gate_exps.weight", nullptr);
    if (!rg) {
        std::printf("路由专家未挂载\n");
        return 1;
    }

    const int32_t dim = 5120, inter = 2304, nx = 384;
    const int32_t rows_shared = static_cast<int32_t>(sg->n_out);       // 2304
    const int32_t rows_exp = static_cast<int32_t>(rg->n_out / nx);     // 2304

    float* d_x = nullptr;
    float* d_yg = nullptr;
    float* d_yu = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_x, dim * 4);
    cudaMalloc(&d_yg, inter * 4);
    cudaMalloc(&d_yu, inter * 4);
    cudaMalloc(&d_out, dim * 4);
    std::vector<float> x(static_cast<size_t>(dim), 0.01f);
    cudaMemcpy(d_x, x.data(), dim * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    const int N = 40;

    // ---- A：单独跑共享专家 ----
    auto t0 = Clock::now();
    for (int i = 0; i < N; ++i) {
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(sg->device_ptr), d_x,
                       d_yg, rows_shared, dim);
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(su->device_ptr), d_x,
                       d_yu, rows_shared, dim);
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(sd->device_ptr), d_yg,
                       d_out, dim, inter);
    }
    cudaDeviceSynchronize();
    auto t1 = Clock::now();
    const double alone = ms(t0, t1) / N;

    // ---- B：先跑 6 次路由专家 GEMV（IQ1_S），再跑共享专家 ----
    t0 = Clock::now();
    for (int i = 0; i < N; ++i) {
        // 模拟 6 个路由专家的 gate+up+down
        for (int e = 0; e < 6; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(rg->device_ptr) +
                               static_cast<int64_t>(e) * rows_exp * 50;
            cuda::GemvIq1sDesc d;
            d.weights = reinterpret_cast<const cuda::BlockIQ1S*>(p);
            d.x = d_x;
            d.y = d_yg;
            d.n_rows = rows_exp;
            d.n_cols = dim;
            cuda::gemv_iq1s(d);
        }
        // 共享专家
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(sg->device_ptr), d_x,
                       d_yg, rows_shared, dim);
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(su->device_ptr), d_x,
                       d_yu, rows_shared, dim);
        cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(sd->device_ptr), d_yg,
                       d_out, dim, inter);
    }
    cudaDeviceSynchronize();
    t1 = Clock::now();
    const double with_experts = ms(t0, t1) / N;

    // ---- C：只跑 6 次路由专家 ----
    t0 = Clock::now();
    for (int i = 0; i < N; ++i) {
        for (int e = 0; e < 6; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(rg->device_ptr) +
                               static_cast<int64_t>(e) * rows_exp * 50;
            cuda::GemvIq1sDesc d;
            d.weights = reinterpret_cast<const cuda::BlockIQ1S*>(p);
            d.x = d_x;
            d.y = d_yg;
            d.n_rows = rows_exp;
            d.n_cols = dim;
            cuda::gemv_iq1s(d);
        }
    }
    cudaDeviceSynchronize();
    t1 = Clock::now();
    const double experts_only = ms(t0, t1) / N;

    std::printf("\n=== 单层 MoE 拆解（%d 次平均）===\n", N);
    std::printf("  A 只跑共享专家(3 GEMV)       %8.3f ms\n", alone);
    std::printf("  C 只跑路由专家(6 GEMV)       %8.3f ms\n", experts_only);
    std::printf("  B 先路由再共享               %8.3f ms\n", with_experts);
    std::printf("  A + C (若完全串行应等于)     %8.3f ms\n", alone + experts_only);
    std::printf("  争用开销 B - (A+C)           %8.3f ms\n", with_experts - alone - experts_only);
    std::printf("\n=== x40 层 ===\n");
    std::printf("  共享专家 %8.1f ms  (独立)\n", alone * 40);
    std::printf("  路由专家 %8.1f ms\n", experts_only * 40);
    std::printf("  合计 %8.1f ms\n", with_experts * 40);

    cudaFree(d_x);
    cudaFree(d_yg);
    cudaFree(d_yu);
    cudaFree(d_out);
    return 0;
}
