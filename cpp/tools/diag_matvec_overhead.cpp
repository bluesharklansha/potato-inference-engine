// 测 gpu_matvec 完整调用（含同步）vs 纯 kernel
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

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

    const char* names[] = {
        "blk.0.ffn_gate_shexp.weight",   // 5120 -> 2304
        "blk.0.ffn_down_shexp.weight",   // 2304 -> 5120
        "blk.0.ffn_up_shexp.weight",     // 5120 -> 2304
        "output.weight",                 // 5120 -> 129280
    };

    const int N = 100;

    std::printf("\n=== gpu_matvec 完整调用 vs 单次搬运开销 ===\n");
    std::printf("%-32s %-12s %10s\n", "张量", "形状", "ms/次");

    for (const char* nm : names) {
        const GpuTensor* t = store.ensure(loader, nm, nullptr);
        if (!t) {
            std::printf("%-32s 未挂载\n", nm);
            continue;
        }
        std::vector<float> x(static_cast<size_t>(t->n_in), 0.01f);
        std::vector<float> y(static_cast<size_t>(t->n_out), 0.0f);

        // 预热
        if (!gpu_matvec(*t, x.data(), y.data())) {
            std::printf("%-32s gpu_matvec 失败\n", nm);
            continue;
        }

        auto a = Clock::now();
        for (int i = 0; i < N; ++i) {
            gpu_matvec(*t, x.data(), y.data());
        }
        auto b = Clock::now();
        const double v = ms(a, b) / N;

        char shape[64];
        std::snprintf(shape, sizeof(shape), "%lld->%lld", (long long)t->n_in,
                      (long long)t->n_out);
        std::printf("%-32s %-12s %10.3f\n", nm, shape, v);
    }

    // 纯 sync 空转基准
    {
        cudaStream_t st = nullptr;
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        const int M = 1000;
        auto a0 = Clock::now();
        for (int i = 0; i < M; ++i) cudaStreamSynchronize(st);
        auto b0 = Clock::now();
        std::printf("\n=== 空 stream sync x %d ===\n  %.4f ms/次\n", M,
                    ms(a0, b0) / M);
        cudaStreamDestroy(st);
    }

    // 空转基准：只做 stream sync，看固定开销
    std::printf("\n=== 固定开销对照 ===\n");
    {
        std::vector<float> x(5120, 0.01f);
        std::vector<float> y(129280, 0.0f);
        const GpuTensor* t = store.ensure(loader, "output.weight", nullptr);
        if (t) {
            gpu_matvec(*t, x.data(), y.data());
            auto a = Clock::now();
            for (int i = 0; i < N; ++i) gpu_matvec(*t, x.data(), y.data());
            auto b = Clock::now();
            std::printf("  output (5120->129280)  %8.3f ms/次\n", ms(a, b) / N);
        }
    }
    return 0;
}
