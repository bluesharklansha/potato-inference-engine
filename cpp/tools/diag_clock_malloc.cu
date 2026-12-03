//
//
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static void sample(const char* tag) {
    std::printf("  [%s] ", tag);
    std::fflush(stdout);
    std::system("nvidia-smi --query-gpu=clocks.current.graphics,power.draw,"
                "memory.used --format=csv,noheader -i 0");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaSetDevice(0);

    std::printf("=== A.  cudaMalloc + memcpy===\n");
    sample("start");
    {
        const int N_TENSORS = 4000;   // 模拟 40 层 x 100 张量
        const size_t SZ = 8 << 20;
        std::vector<void*> ptrs;
        std::vector<unsigned char> host(SZ, 0x5A);

        auto t0 = Clock::now();
        for (int i = 0; i < N_TENSORS; ++i) {
            void* p = nullptr;
            if (cudaMalloc(&p, SZ) != cudaSuccess) {
                std::printf("   %d  malloc \n", i);
                break;
            }
            cudaMemcpy(p, host.data(), SZ, cudaMemcpyHostToDevice);
            ptrs.push_back(p);
            if (i == 300) sample("300");
            if (i == 1500) sample("1500");
            if (i == 3000) sample("3000");
        }
        std::printf("   %zu  x 8 MiB = %.1f GiB,  %.0f ms\n",
                    ptrs.size(), ptrs.size() * 8.0 / 1024.0,
                    ms(t0, Clock::now()));
        sample("end");
        for (void* p : ptrs) cudaFree(p);
    }

    cudaDeviceSynchronize();
    { auto t0 = Clock::now(); while (ms(t0, Clock::now()) < 3000) {} }

    std::printf("\n=== B.  malloc +  memcpy ===\n");
    sample("start");
    {
        const size_t TOTAL = size_t(2.4 * 1024 * 1024 * 1024);
        const size_t SZ = 8 << 20;
        void* big = nullptr;
        if (cudaMalloc(&big, TOTAL) == cudaSuccess) {
            std::vector<unsigned char> host(SZ, 0x5A);
            auto t0 = Clock::now();
            for (size_t off = 0; off < TOTAL; off += SZ) {
                cudaMemcpy(static_cast<char*>(big) + off, host.data(), SZ,
                           cudaMemcpyHostToDevice);
            }
            std::printf("  2.4 GiB,  %.0f ms\n", ms(t0, Clock::now()));
            sample("end");
            cudaFree(big);
        } else {
            std::printf("   malloc \n");
        }
    }

    return 0;
}
