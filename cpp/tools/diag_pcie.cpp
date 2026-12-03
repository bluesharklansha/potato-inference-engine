// 实测 H2D 带宽：不同大小、不同方式
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::printf("无 GPU\n");
        return 1;
    }
    std::printf("=== %s ===\n", prop.name);
    std::printf("SM count: %d\n", prop.multiProcessorCount);
    std::printf("globalMem: %.0f MiB\n\n", prop.totalGlobalMem / 1048576.0);

    // 各种大小的 H2D
    struct Case { const char* name; int64_t bytes; };
    const Case cases[] = {
        {"2.3 MB (单专家 gate)", 2304000},
        {"6.9 MB (单专家三块)", 6912000},
        {"543 MB (LM head)", 543000000LL / 1024},
        {"1 KB (输入向量)", 1024},
        {"517 KB (logits 回传)", 517120},
    };

    for (const auto& c : cases) {
        void* d = nullptr;
        std::vector<uint8_t> h(static_cast<size_t>(c.bytes));
        // 触碰所有页，避免首次缺页影响
        for (size_t i = 0; i < h.size(); i += 4096) h[i] = 1;

        if (cudaMalloc(&d, static_cast<size_t>(c.bytes)) != cudaSuccess) {
            std::printf("%-28s 分配失败\n", c.name);
            continue;
        }

        // 预热
        cudaMemcpy(d, h.data(), static_cast<size_t>(c.bytes),
                   cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        const int N = 20;
        auto a = Clock::now();
        for (int i = 0; i < N; ++i) {
            cudaMemcpy(d, h.data(), static_cast<size_t>(c.bytes),
                       cudaMemcpyHostToDevice);
        }
        cudaDeviceSynchronize();
        auto b = Clock::now();
        const double t = ms(a, b) / N;
        const double gbs = (c.bytes / 1e9) / (t / 1000.0);
        std::printf("%-28s %8.3f ms  %7.2f GB/s\n", c.name, t, gbs);
        cudaFree(d);
    }

    // D2H
    std::printf("\n--- D2H ---\n");
    for (const auto& c : cases) {
        void* d = nullptr;
        std::vector<uint8_t> h(static_cast<size_t>(c.bytes));
        if (cudaMalloc(&d, static_cast<size_t>(c.bytes)) != cudaSuccess) continue;
        cudaMemset(d, 0, static_cast<size_t>(c.bytes));
        cudaDeviceSynchronize();
        const int N = 20;
        auto a = Clock::now();
        for (int i = 0; i < N; ++i) {
            cudaMemcpy(h.data(), d, static_cast<size_t>(c.bytes),
                       cudaMemcpyDeviceToHost);
        }
        cudaDeviceSynchronize();
        auto b = Clock::now();
        const double t = ms(a, b) / N;
        const double gbs = (c.bytes / 1e9) / (t / 1000.0);
        std::printf("%-28s %8.3f ms  %7.2f GB/s\n", c.name, t, gbs);
        cudaFree(d);
    }
    return 0;
}
