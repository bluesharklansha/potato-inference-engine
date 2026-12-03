// ============================================================================
//
//
//
// ============================================================================
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>

namespace {

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

__global__ void busy_kernel(float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] * 1.0001f + 1.0f;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    std::printf("devices: %d\n\n", ndev);
    if (ndev < 2) {
        std::printf("need 2 GPUs\n");
        return 1;
    }

    const int n = 2304;
    const int iters = 200;

    float* buf[2] = {nullptr, nullptr};
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaMalloc(&buf[d], n * sizeof(float));
        cudaMemset(buf[d], 0, n * sizeof(float));
        cudaDeviceSynchronize();
    }

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        for (int i = 0; i < 20; ++i) busy_kernel<<<9, 256>>>(buf[d], n);
        cudaDeviceSynchronize();

        auto a = Clock::now();
        for (int i = 0; i < iters; ++i) busy_kernel<<<9, 256>>>(buf[d], n);
        cudaDeviceSynchronize();
        auto b = Clock::now();
        std::printf("[A] dev%d  %d  kernel: %.3f ms  (%.3f ms/)\n", d,
                    iters, ms(a, b), ms(a, b) / iters);
    }

    {
        auto a = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const int d = i & 1;
            cudaSetDevice(d);
            busy_kernel<<<9, 256>>>(buf[d], n);
            cudaDeviceSynchronize();
        }
        auto b = Clock::now();
        std::printf("[B] dev0/1  %d (): %.3f ms  (%.3f ms/)\n",
                    iters, ms(a, b), ms(a, b) / iters);
    }

    {
        auto a = Clock::now();
        for (int i = 0; i < iters; ++i) {
            const int d = i & 1;
            cudaSetDevice(d);
            busy_kernel<<<9, 256>>>(buf[d], n);
        }
        cudaDeviceSynchronize();
        auto b = Clock::now();
        std::printf("[C] dev0/1  %d (): %.3f ms  (%.3f ms/)\n",
                    iters, ms(a, b), ms(a, b) / iters);
    }

    {
        const int m = 10000;
        auto a = Clock::now();
        for (int i = 0; i < m; ++i) cudaSetDevice(i & 1);
        auto b = Clock::now();
        std::printf("[D]  cudaSetDevice  %d : %.3f ms  (%.4f ms/)\n",
                    m, ms(a, b), ms(a, b) / m);
    }

    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaFree(buf[d]);
    }
    return 0;
}
