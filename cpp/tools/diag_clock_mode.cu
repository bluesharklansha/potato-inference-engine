//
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

__global__ void heavy_kernel(float* out, const float* in, int n, int rep) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = in[idx];
    for (int r = 0; r < rep; ++r) {
        v = v * 1.000001f + 0.5f;
        v = v / 1.000001f;
    }
    out[idx] = v;
}

static void sample_clock(const char* tag) {
    std::printf("  [%s] ", tag);
    std::fflush(stdout);
    const int rc = std::system(
        "nvidia-smi --query-gpu=clocks.current.graphics,power.draw "
        "--format=csv,noheader -i 0");
    (void)rc;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaSetDevice(0);

    const int N = 1 << 22;         // 4M floats
    const int REP = 40;   // light: ~0.5 ms per launch
    float* d_out = nullptr;
    float* d_in = nullptr;
    cudaMalloc(&d_out, N * 4);
    cudaMalloc(&d_in, N * 4);
    cudaMemset(d_in, 0, N * 4);

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    for (int i = 0; i < 5; ++i) heavy_kernel<<<blocks, threads>>>(d_out, d_in, N, REP);
    cudaDeviceSynchronize();

    const int ROUNDS = 3000;
    const int BATCH = 100;

    std::printf("=== A.  kernel  cudaDeviceSynchronize ===\n");
    sample_clock("start");
    {
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            heavy_kernel<<<blocks, threads>>>(d_out, d_in, N, REP);
            cudaDeviceSynchronize();
            if (i == 300) sample_clock("300");
            if (i == 1000) sample_clock("1000");
            if (i == 2000) sample_clock("2000");
        }
        std::printf("   %.0f ms (%.2f ms/kernel)\n", ms(t0, Clock::now()),
                    ms(t0, Clock::now()) / ROUNDS);
    }
    sample_clock("end");

    cudaDeviceSynchronize();
    std::printf("\n---  3  ---\n");
    {
        auto t0 = Clock::now();
        while (ms(t0, Clock::now()) < 3000) {
        }
    }

    std::printf("\n=== B. Vulkan +  ===\n");
    sample_clock("start");
    {
        auto t0 = Clock::now();
        for (int r = 0; r < ROUNDS / BATCH; ++r) {
            for (int i = 0; i < BATCH; ++i) {
                heavy_kernel<<<blocks, threads>>>(d_out, d_in, N, REP);
            }
            cudaDeviceSynchronize();
            if (r == 1) sample_clock("batch1");
            if (r == 2) sample_clock("batch2");
            if (r == 3) sample_clock("batch3");
        }
        std::printf("   %.0f ms (%.2f ms/kernel)\n", ms(t0, Clock::now()),
                    ms(t0, Clock::now()) / ROUNDS);
    }
    sample_clock("end");

    std::printf("\n=== C.  kernel  cudaStreamSynchronize ===\n");
    sample_clock("start");
    {
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            heavy_kernel<<<blocks, threads, 0, st>>>(d_out, d_in, N, REP);
            cudaStreamSynchronize(st);
            if (i == 300) sample_clock("300");
            if (i == 1000) sample_clock("1000");
        }
        std::printf("   %.0f ms (%.2f ms/kernel)\n", ms(t0, Clock::now()),
                    ms(t0, Clock::now()) / ROUNDS);
        cudaStreamDestroy(st);
    }
    sample_clock("end");

    cudaFree(d_out);
    cudaFree(d_in);
    return 0;
}
