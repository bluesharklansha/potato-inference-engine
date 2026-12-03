// ============================================================================
//
//
//
// ============================================================================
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

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("no cuda device\n");
        return 1;
    }
    std::printf("visible GPUs: %d\n\n", ndev);

    const int64_t kExpert = 6912000;    // 6.9 MB
    const int64_t kSmall = 2304000;     // 2.3 MB
    const int64_t kTiny = 20480;        // 20 KB (5120 float)

    for (int dev = 0; dev < ndev; ++dev) {
        cudaSetDevice(dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        std::printf("=== GPU %d: %s (sm_%d%d, %d SM) ===\n", dev, prop.name,
                    prop.major, prop.minor, prop.multiProcessorCount);

        int64_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(reinterpret_cast<size_t*>(&free_mem),
                       reinterpret_cast<size_t*>(&total_mem));
        std::printf("  VRAM: %.0f / %.0f MiB free\n", free_mem / 1048576.0,
                    total_mem / 1048576.0);

        const int64_t sizes[3] = {kExpert, kSmall, kTiny};
        const char* names[3] = {"6.9 MB (expert x3)", "2.3 MB (expert x1)",
                                "20 KB (input vec)"};

        for (int si = 0; si < 3; ++si) {
            const int64_t bytes = sizes[si];
            void* d = nullptr;
            if (cudaMalloc(&d, static_cast<size_t>(bytes)) != cudaSuccess) {
                std::printf("  %-20s malloc failed\n", names[si]);
                continue;
            }
            std::vector<uint8_t> h(static_cast<size_t>(bytes), 1);
            for (size_t i = 0; i < h.size(); i += 4096) h[i] = 2;

            // warmup
            for (int i = 0; i < 3; ++i) {
                cudaMemcpy(d, h.data(), static_cast<size_t>(bytes),
                           cudaMemcpyHostToDevice);
            }
            cudaDeviceSynchronize();

            const int N = 30;
            auto a = Clock::now();
            for (int i = 0; i < N; ++i) {
                cudaMemcpy(d, h.data(), static_cast<size_t>(bytes),
                           cudaMemcpyHostToDevice);
            }
            cudaDeviceSynchronize();
            auto b = Clock::now();
            const double t_h2d = ms(a, b) / N;

            a = Clock::now();
            for (int i = 0; i < N; ++i) {
                cudaMemcpy(h.data(), d, static_cast<size_t>(bytes),
                           cudaMemcpyDeviceToHost);
            }
            cudaDeviceSynchronize();
            b = Clock::now();
            const double t_d2h = ms(a, b) / N;

            std::printf("  %-20s H2D %7.3f ms (%6.2f GB/s)  D2H %7.3f ms (%6.2f GB/s)\n",
                        names[si], t_h2d,
                        (bytes / 1e9) / (t_h2d / 1000.0), t_d2h,
                        (bytes / 1e9) / (t_d2h / 1000.0));
            cudaFree(d);
        }
        std::printf("\n");
    }

    if (ndev >= 2) {
        std::printf("=== P2P ===\n");
        int can = 0;
        cudaDeviceCanAccessPeer(&can, 0, 1);
        std::printf("  cudaDeviceCanAccessPeer(0,1) = %d\n", can);
        cudaSetDevice(0);
        cudaError_t e = cudaDeviceEnablePeerAccess(1, 0);
        std::printf("  EnablePeerAccess(0->1): %s\n", cudaGetErrorString(e));
    }
    return 0;
}
