// GEMV kernel 吞吐基准：找出哪个类型/形状最慢
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda/gemv_qk.cuh"
#include "cuda/iq1s.cuh"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/// 对一个已常驻显存的张量反复做 GEMV，返回平均毫秒
double bench(const GpuTensor& t, int iters) {
    float* d_x = nullptr;
    float* d_y = nullptr;
    const size_t xb = static_cast<size_t>(t.n_in) * 4;
    const size_t yb = static_cast<size_t>(t.n_out) * 4;
    if (cudaMalloc(&d_x, xb) != cudaSuccess) return -1;
    if (cudaMalloc(&d_y, yb) != cudaSuccess) {
        cudaFree(d_x);
        return -1;
    }
    std::vector<float> x(static_cast<size_t>(t.n_in), 0.01f);
    cudaMemcpy(d_x, x.data(), xb, cudaMemcpyHostToDevice);

    const int32_t nr = static_cast<int32_t>(t.n_out);
    const int32_t nc = static_cast<int32_t>(t.n_in);

    auto run = [&]() -> cudaError_t {
        switch (t.type_id) {
            case 14:
                return cuda::gemv_q6k(
                    static_cast<const cuda::BlockQ6K*>(t.device_ptr), d_x, d_y,
                    nr, nc);
            case 13:
                return cuda::gemv_q5k(
                    static_cast<const cuda::BlockQ5K*>(t.device_ptr), d_x, d_y,
                    nr, nc);
            case 19: {
                cuda::GemvIq1sDesc d;
                d.weights = static_cast<const cuda::BlockIQ1S*>(t.device_ptr);
                d.x = d_x;
                d.y = d_y;
                d.n_rows = nr;
                d.n_cols = nc;
                return cuda::gemv_iq1s(d);
            }
            default:
                return cudaErrorInvalidValue;
        }
    };

    if (run() != cudaSuccess) {
        cudaFree(d_x);
        cudaFree(d_y);
        return -1;
    }
    cudaDeviceSynchronize();

    auto a0 = Clock::now();
    for (int i = 0; i < iters; ++i) run();
    cudaDeviceSynchronize();
    auto a1 = Clock::now();

    cudaFree(d_x);
    cudaFree(d_y);
    return ms(a0, a1) / iters;
}

const char* tn(int id) {
    switch (id) {
        case 14: return "Q6_K";
        case 13: return "Q5_K";
        case 19: return "IQ1_S";
        default: return "?";
    }
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("GPU: %s\n", err.c_str());
        return 1;
    }

    const char* names[] = {
        "blk.0.ffn_gate_shexp.weight",   // Q6_K 5120->2304
        "blk.0.attn_q_a.weight",         // Q6_K 5120->1280
        "blk.0.attn_q_b.weight",         // Q6_K 1280->32768  <- 最大
        "blk.0.attn_output_a.weight",    // Q6_K 8192->4096
        "output.weight",                 // Q6_K 5120->129280  <- LM head
        "token_embd.weight",             // Q6_K 5120->129280
        "blk.0.ffn_gate_exps.weight",    // IQ1_S 大
        "blk.20.ffn_gate_exps.weight",   // IQ1_S (层 20 之后)
    };

    std::printf("\n=== GEMV 吞吐基准（整张量常驻）===\n");
    std::printf("%-32s %-8s %-12s %10s %12s\n", "张量", "类型", "形状",
                "ms", "GB/s");

    for (const char* nm : names) {
        const GpuTensor* t = store.ensure(loader, nm, nullptr);
        if (!t) continue;
        const int iters = 20;
        const double v = bench(*t, iters);
        if (v <= 0) continue;
        const double bytes = static_cast<double>(t->bytes);
        const double gbs = bytes / (v * 1e6);
        std::printf("%-32s %-8s %5lld->%-6lld %10.3f %12.1f\n", nm,
                    tn(t->type_id), (long long)t->n_in, (long long)t->n_out,
                    v, gbs);
    }

    std::printf("\n参考：PCIe Gen1 x16 理论 4 GB/s, 实测 H2D 约 1.1 GB/s\n");
    std::printf("显卡显存带宽：CMP 40HX 应该远高于此，若 GB/s 很低说明 kernel 有问题\n");
    return 0;
}
