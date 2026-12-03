// 拆解 7ms 的构成：分别测 memcpy / gemv / sync
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/iq1s.cuh"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;

    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open failed: %s\n", err.c_str());
        return 1;
    }

    QuantWeight gate;
    if (!weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &gate)) return 1;

    const int64_t gb = gate.total_bytes() / 384;
    const int32_t rpe = static_cast<int32_t>(gate.n_out / 384);
    const int32_t ncols = static_cast<int32_t>(gate.n_in);
    const uint8_t* src = gate.data;

    void* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_w, static_cast<size_t>(gb));
    cudaMalloc(&d_x, static_cast<size_t>(ncols) * 4);
    cudaMalloc(&d_y, static_cast<size_t>(rpe) * 4);

    std::vector<float> hx(ncols, 0.1f), hy(rpe, 0.0f);

    const int N = 30;
    // 1. 只做 H2D
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpy(d_w, src + (i % 6) * gb, static_cast<size_t>(gb),
                   cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();
    std::printf("H2D 2.3MB x%d:            %.3f ms/次\n", N, ms_since(t0) / N);

    // 2. 只做 kernel（不 sync）
    cuda::GemvIq1sDesc d;
    d.weights = static_cast<const cuda::BlockIQ1S*>(d_w);
    d.x = d_x;
    d.y = d_y;
    d.n_rows = rpe;
    d.n_cols = ncols;
    cudaMemcpy(d_x, hx.data(), static_cast<size_t>(ncols) * 4,
               cudaMemcpyHostToDevice);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) cuda::gemv_iq1s(d);
    cudaDeviceSynchronize();
    std::printf("kernel x%d（批量，一次 sync）: %.3f ms/次\n", N,
                ms_since(t0) / N);

    // 3. kernel + 每次 sync
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        cuda::gemv_iq1s(d);
        cudaDeviceSynchronize();
    }
    std::printf("kernel + 每次 sync x%d:      %.3f ms/次\n", N,
                ms_since(t0) / N);

    // 4. D2H 小传输
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpy(hy.data(), d_y, static_cast<size_t>(rpe) * 4,
                   cudaMemcpyDeviceToHost);
    }
    std::printf("D2H 2304 float x%d:        %.3f ms/次\n", N, ms_since(t0) / N);

    // 5. cudaMalloc/free 成本
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        void* p = nullptr;
        cudaMalloc(&p, 2304000);
        cudaFree(p);
    }
    std::printf("cudaMalloc+Free 2.3MB x%d: %.3f ms/次\n", N, ms_since(t0) / N);

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    return 0;
}
