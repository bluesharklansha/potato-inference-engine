// 精确定位单专家 15 ms 的去向
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda/expert_mover.cuh"
#include "cuda/gemv_iq2.cuh"
#include "cuda/iq1s.cuh"
#include "gguf_loader.hpp"
#include "linear.hpp"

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

    QuantWeight g, u, d;
    if (!weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &g) ||
        !weight_by_name(loader, "blk.0.ffn_up_exps.weight", &u) ||
        !weight_by_name(loader, "blk.0.ffn_down_exps.weight", &d)) {
        std::printf("找不到专家张量\n");
        return 1;
    }

    const int32_t dim = 5120, inter = 2304, nx = 384;
    const int64_t rpe_g = g.n_out / nx;
    const int64_t rb_g = g.row_bytes();
    const int64_t gb = rpe_g * rb_g;
    std::printf("单专家 gate %lld 字节 (%.2f MB)\n", (long long)gb, gb / 1e6);

    // 分配
    const int64_t slot = gb + (1 << 20);
    void* d_w = nullptr;
    void* d_x = nullptr;
    void* d_y = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_w, static_cast<size_t>(slot));
    cudaMalloc(&d_x, dim * 4);
    cudaMalloc(&d_y, inter * 4);
    cudaMalloc(&d_out, dim * 4);

    std::vector<float> x(static_cast<size_t>(dim), 0.01f);
    std::vector<float> y(static_cast<size_t>(dim), 0.0f);
    std::vector<float> hg(static_cast<size_t>(inter), 0.0f);

    cudaMemcpy(d_x, x.data(), dim * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    const uint8_t* src = g.data + 0 * rpe_g * rb_g;   // 专家 0

    const int N = 20;
    // 预热
    cudaMemcpy(d_w, src, static_cast<size_t>(gb), cudaMemcpyHostToDevice);
    cuda::GemvIq1sDesc desc;
    desc.weights = static_cast<const cuda::BlockIQ1S*>(d_w);
    desc.x = static_cast<const float*>(d_x);
    desc.y = static_cast<float*>(d_y);
    desc.n_rows = static_cast<int32_t>(rpe_g);
    desc.n_cols = dim;
    cuda::gemv_iq1s(desc);
    cudaDeviceSynchronize();

    // 1) 只搬
    auto a = Clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpy(d_w, src, static_cast<size_t>(gb), cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();
    auto b = Clock::now();
    const double t_mem = ms(a, b) / N;

    // 2) 只算
    a = Clock::now();
    for (int i = 0; i < N; ++i) cuda::gemv_iq1s(desc);
    cudaDeviceSynchronize();
    b = Clock::now();
    const double t_gemv = ms(a, b) / N;

    // 3) 搬 + 算（同 ExpertStream）
    a = Clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpy(d_w, src, static_cast<size_t>(gb), cudaMemcpyHostToDevice);
        cuda::gemv_iq1s(desc);
    }
    cudaDeviceSynchronize();
    b = Clock::now();
    const double t_both = ms(a, b) / N;

    // 4) 搬 + 算 + D2H
    a = Clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpy(d_w, src, static_cast<size_t>(gb), cudaMemcpyHostToDevice);
        cuda::gemv_iq1s(desc);
        cudaMemcpy(hg.data(), d_y, inter * 4, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();
    b = Clock::now();
    const double t_full = ms(a, b) / N;

    std::printf("\n=== 单专家一次 GEMV 拆解（%d 次平均）===\n", N);
    std::printf("  H2D 2.3 MB          %7.3f ms\n", t_mem);
    std::printf("  GEMV 5120->2304     %7.3f ms\n", t_gemv);
    std::printf("  H2D + GEMV          %7.3f ms\n", t_both);
    std::printf("  H2D + GEMV + D2H    %7.3f ms\n", t_full);
    std::printf("\n=== 外推单专家（3 次 GEMV + 3 次 H2D）===\n");
    std::printf("  按 t_full x 3       %7.3f ms\n", t_full * 3);
    std::printf("  实测 ExpertStream    ~15.000 ms\n");

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_out);
    return 0;
}
