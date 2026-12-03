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

__global__ void gemv_like(const float* __restrict__ w,
                          const float* __restrict__ x, float* __restrict__ y,
                          int n_rows, int n_cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    const float* wr = w + static_cast<long long>(row) * n_cols;
    float acc = 0.0f;
    for (int i = 0; i < n_cols; ++i) acc += wr[i] * x[i];
    y[row] = acc;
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

    const double FILL_GB = (argc > 1) ? atof(argv[1]) : 6.0;

    std::printf("===  %.1f GiB ===\n", FILL_GB);
    std::vector<void*> hogs;
    {
        const size_t SZ = 256 << 20;
        const int n = static_cast<int>(FILL_GB * 1024 / 256);
        for (int i = 0; i < n; ++i) {
            void* p = nullptr;
            if (cudaMalloc(&p, SZ) != cudaSuccess) {
                std::printf("   %d  %.1f GiB\n", i,
                            hogs.size() * 256.0 / 1024.0);
                break;
            }
            cudaMemset(p, 0, SZ);
            hogs.push_back(p);
        }
        std::printf("   %.1f GiB\n", hogs.size() * 256.0 / 1024.0);
    }
    sample("after-fill");

    const int NR = 2304;
    const int NC = 5120;
    float* dW = nullptr;
    float* dX = nullptr;
    float* dY = nullptr;
    cudaMalloc(&dW, static_cast<size_t>(NR) * NC * 4);
    cudaMalloc(&dX, NC * 4);
    cudaMalloc(&dY, NR * 4);
    cudaMemset(dW, 0, static_cast<size_t>(NR) * NC * 4);

    const int threads = 256;
    const int blocks = (NR + threads - 1) / threads;

    for (int i = 0; i < 5; ++i)
        gemv_like<<<blocks, threads>>>(dW, dX, dY, NR, NC);
    cudaDeviceSynchronize();

    std::printf("\n===  +  GEMV===\n");
    sample("start");
    {
        const int ROUNDS = 2000;
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            gemv_like<<<blocks, threads>>>(dW, dX, dY, NR, NC);
            cudaDeviceSynchronize();
            if (i == 200) sample("200");
            if (i == 600) sample("600");
            if (i == 1200) sample("1200");
        }
        std::printf("  %d , %.0f ms, %.2f ms/\n", ROUNDS,
                    ms(t0, Clock::now()), ms(t0, Clock::now()) / ROUNDS);
    }
    sample("end");

    cudaFree(dW);
    cudaFree(dX);
    cudaFree(dY);
    for (void* p : hogs) cudaFree(p);
    return 0;
}
