//
//
//   down: 5120 x 2304
//
//
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace wmma = nvcuda::wmma;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// fp16 GEMV with TensorCore: y[1,N] = x[1,K] * W[N,K]^T
__global__ void gemv_fp16_tc(const __half* __restrict__ x,
                             const __half* __restrict__ w,
                             float* __restrict__ y, int N, int K) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row0 = warp_id * 16;
    if (row0 >= N) return;

    __shared__ __align__(32) __half sh_a[16 * 16];
    __shared__ __align__(32) float sh_c[16 * 16];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int lane = threadIdx.x & 31;
    const int rows = (row0 + 16 <= N) ? 16 : (N - row0);

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = lane; i < 256; i += 32) {
            const int m = i & 15;
            const int k = i >> 4;
            sh_a[k * 16 + m] = x[k0 + k];
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major>
            a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>
            b_frag;
        wmma::load_matrix_sync(a_frag, sh_a, 16);
        wmma::load_matrix_sync(
            b_frag, w + static_cast<long long>(row0) * K + k0, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }

    wmma::store_matrix_sync(sh_c, c_frag, 16, wmma::mem_row_major);
    __syncwarp();
    if (lane < rows) {
        y[row0 + lane] = sh_c[lane];
    }
    __syncwarp();
}

__global__ void gemv_f32(const float* __restrict__ x,
                         const float* __restrict__ w, float* __restrict__ y,
                         int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* wr = w + static_cast<long long>(row) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += x[k] * wr[k];
    y[row] = acc;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int dev = (argc > 1) ? atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("=== device %d: %s, sm_%d%d ===\n", dev, prop.name, prop.major,
                prop.minor);

    struct Shape {
        const char* name;
        int N, K;
    };
    const Shape shapes[] = {
        {"gate 2304x5120", 2304, 5120},
        {"down 5120x2304", 5120, 2304},
    };

    for (const auto& sh : shapes) {
        const int N = sh.N, K = sh.K;
        const size_t wb = static_cast<size_t>(N) * K;
        std::printf("\n--- %s (%.1f MiB fp32) ---\n", sh.name,
                    wb * 4.0 / 1048576.0);

        float* dWf = nullptr;
        __half* dWh = nullptr;
        __half* dXh = nullptr;
        float* dXf = nullptr;
        float* dY = nullptr;
        cudaMalloc(&dWf, wb * 4);
        cudaMalloc(&dWh, wb * 2);
        cudaMalloc(&dXh, K * 2);
        cudaMalloc(&dXf, K * 4);
        cudaMalloc(&dY, N * 4);

        std::vector<float> hW(wb, 0.01f);
        std::vector<__half> hWh(wb);
        for (size_t i = 0; i < wb; ++i) hWh[i] = __float2half(0.01f);
        std::vector<__half> hX(K, __float2half(0.5f));
        std::vector<float> hXf(K, 0.5f);

        cudaMemcpy(dWf, hW.data(), wb * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dWh, hWh.data(), wb * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dXh, hX.data(), K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dXf, hXf.data(), K * 4, cudaMemcpyHostToDevice);

        const int ITER = 50;

        // A. fp32 CUDA core
        {
            dim3 blk(256);
            dim3 grd((N + 255) / 256);
            for (int i = 0; i < 5; ++i) gemv_f32<<<grd, blk>>>(dXf, dWf, dY, N, K);
            cudaDeviceSynchronize();
            auto a = Clock::now();
            for (int i = 0; i < ITER; ++i)
                gemv_f32<<<grd, blk>>>(dXf, dWf, dY, N, K);
            cudaDeviceSynchronize();
            auto b = Clock::now();
            const double t = ms(a, b) / ITER;
            std::printf("  A fp32 CUDA core : %7.3f ms  %6.0f GB/s\n", t,
                        wb * 4.0 / 1e9 / (t / 1000.0));
        }

        // B. TensorCore
        {
            const int warps = (N + 15) / 16;
            dim3 blk(128);
            dim3 grd((warps * 32 + 127) / 128);
            cudaError_t e = cudaGetLastError();
            gemv_fp16_tc<<<grd, blk>>>(dXh, dWh, dY, N, K);
            e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                std::printf("  B TensorCore     : launch failed: %s\n",
                            cudaGetErrorString(e));
            } else {
                for (int i = 0; i < 5; ++i)
                    gemv_fp16_tc<<<grd, blk>>>(dXh, dWh, dY, N, K);
                cudaDeviceSynchronize();
                auto a = Clock::now();
                for (int i = 0; i < ITER; ++i)
                    gemv_fp16_tc<<<grd, blk>>>(dXh, dWh, dY, N, K);
                cudaDeviceSynchronize();
                auto b = Clock::now();
                const double t = ms(a, b) / ITER;
                std::printf("  B TensorCore     : %7.3f ms  %6.0f GB/s\n", t,
                            wb * 2.0 / 1e9 / (t / 1000.0));
            }
        }

        cudaFree(dWf);
        cudaFree(dWh);
        cudaFree(dXh);
        cudaFree(dXf);
        cudaFree(dY);
    }

    std::printf("\n===  ===\n");
    std::system("nvidia-smi --query-gpu=index,clocks.current.graphics,clocks.current.sm,power.draw,clocks_throttle_reasons.active --format=csv");
    return 0;
}
