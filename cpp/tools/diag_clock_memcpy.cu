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

__global__ void light_kernel(float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = out[idx] * 1.000001f + 0.5f;
}

static void sample(const char* tag) {
    std::printf("  [%s] ", tag);
    std::fflush(stdout);
    std::system("nvidia-smi --query-gpu=clocks.current.graphics,power.draw "
                "--format=csv,noheader -i 0");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaSetDevice(0);

    const int NX = 5120;
    const int NY = 2304;
    std::vector<float> hx(NX, 0.5f), hy(NY, 0.0f);
    float* dx = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dx, NX * 4);
    cudaMalloc(&dy, NY * 4);

    const int threads = 256;
    const int blocks = (NY + threads - 1) / threads;

    for (int i = 0; i < 10; ++i) light_kernel<<<blocks, threads>>>(dy, NY);
    cudaDeviceSynchronize();

    const int ROUNDS = 3000;

    std::printf("=== D. light kernel +  H2D/D2H gpu_matvec===\n");
    sample("start");
    {
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            cudaMemcpyAsync(dx, hx.data(), NX * 4, cudaMemcpyHostToDevice, st);
            light_kernel<<<blocks, threads, 0, st>>>(dy, NY);
            cudaMemcpyAsync(hy.data(), dy, NY * 4, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (i == 300) sample("300");
            if (i == 1500) sample("1500");
        }
        std::printf("   %.0f ms (%.3f ms/round)\n", ms(t0, Clock::now()),
                    ms(t0, Clock::now()) / ROUNDS);
        sample("end");
        cudaStreamDestroy(st);
    }

    cudaDeviceSynchronize();
    { auto t0 = Clock::now(); while (ms(t0, Clock::now()) < 3000) {} }

    std::printf("\n=== E.  H2D/D2H kernel ===\n");
    sample("start");
    {
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            cudaMemcpy(dx, hx.data(), NX * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(hy.data(), dy, NY * 4, cudaMemcpyDeviceToHost);
            if (i == 300) sample("300");
            if (i == 1500) sample("1500");
        }
        std::printf("   %.0f ms\n", ms(t0, Clock::now()));
        sample("end");
    }

    cudaDeviceSynchronize();
    { auto t0 = Clock::now(); while (ms(t0, Clock::now()) < 3000) {} }

    std::printf("\n=== F.  cudaSetDevice===\n");
    sample("start");
    {
        int ndev = 0;
        cudaGetDeviceCount(&ndev);
        std::printf("   %d\n", ndev);
        auto t0 = Clock::now();
        for (int i = 0; i < ROUNDS; ++i) {
            // 只切到设备 0（不跨卡），对比是否还降频
            const int d = 0;
            cudaSetDevice(d);
            light_kernel<<<blocks, threads>>>(dy, NY);
            cudaDeviceSynchronize();
            if (i == 300) sample("300");
            if (i == 1500) sample("1500");
        }
        std::printf("   %.0f ms\n", ms(t0, Clock::now()));
        sample("end");
    }

    cudaFree(dx);
    cudaFree(dy);
    return 0;
}
