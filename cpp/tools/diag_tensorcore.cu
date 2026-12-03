// ============================================================================
//
//
//
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <chrono>
#include <cstdio>
#include <vector>

namespace wmma = nvcuda::wmma;

namespace {

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

__global__ void gemm_f32_naive(const float* A, const float* B, float* C, int M,
                               int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

__global__ void gemm_wmma(const __half* A, const __half* B, float* C, int M,
                          int N, int K) {
    const int warp_m = (blockIdx.y * blockDim.y + threadIdx.y);
    const int warp_n = (blockIdx.x * blockDim.x + threadIdx.x);
    const int row0 = warp_m * 16;
    const int col0 = warp_n * 16;
    if (row0 >= M || col0 >= N) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, A + row0 * K + k0, K);
        wmma::load_matrix_sync(fb, B + static_cast<int64_t>(k0) * N + col0, N);
        wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(C + static_cast<int64_t>(row0) * N + col0, acc, N,
                            wmma::mem_row_major);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no cuda device\n");
        return 1;
    }
    std::printf("=== %s ===\n", prop.name);
    std::printf("SM: %d x %d, major=%d minor=%d\n", prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor, prop.major, prop.minor);
    std::printf("compute capability %d.%d -> TensorCore %s\n", prop.major,
                prop.minor,
                (prop.major == 7 && prop.minor >= 0) || prop.major >= 8
                    ? "supported (hardware)"
                    : "not supported");

    const int M = 256, N = 1024, K = 1280;

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    __half *dAh = nullptr, *dBh = nullptr;
    cudaMalloc(&dA, M * K * 4);
    cudaMalloc(&dB, static_cast<size_t>(K) * N * 4);
    cudaMalloc(&dC, M * N * 4);
    cudaMalloc(&dAh, M * K * 2);
    cudaMalloc(&dBh, static_cast<size_t>(K) * N * 2);

    std::vector<float> hA(static_cast<size_t>(M) * K, 0.01f);
    std::vector<float> hB(static_cast<size_t>(K) * N, 0.01f);
    std::vector<__half> hAh(static_cast<size_t>(M) * K);
    std::vector<__half> hBh(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < hAh.size(); ++i) hAh[i] = __float2half(hA[i]);
    for (size_t i = 0; i < hBh.size(); ++i) hBh[i] = __float2half(hB[i]);

    cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dAh, hAh.data(), hAh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dBh, hBh.data(), hBh.size() * 2, cudaMemcpyHostToDevice);

    const int N_ITER = 20;

    // na ive
    {
        dim3 blk(16, 16);
        dim3 grd((N + 15) / 16, (M + 15) / 16);
        gemm_f32_naive<<<grd, blk>>>(dA, dB, dC, M, N, K);
        cudaDeviceSynchronize();
        auto a = Clock::now();
        for (int i = 0; i < N_ITER; ++i) {
            gemm_f32_naive<<<grd, blk>>>(dA, dB, dC, M, N, K);
        }
        cudaDeviceSynchronize();
        auto b = Clock::now();
        std::printf("\n[CUDA core GEMM] M=%d N=%d K=%d: %.3f ms\n", M, N, K,
                    ms(a, b) / N_ITER);
    }

    // wmma
    {
        dim3 blk(8, 8);
        dim3 grd((N / 16 + 7) / 8, (M / 16 + 7) / 8);
        gemm_wmma<<<grd, blk>>>(dAh, dBh, dC, M, N, K);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("[WMMA] launch failed: %s\n", cudaGetErrorString(e));
        } else {
            auto a = Clock::now();
            for (int i = 0; i < N_ITER; ++i) {
                gemm_wmma<<<grd, blk>>>(dAh, dBh, dC, M, N, K);
            }
            cudaDeviceSynchronize();
            auto b = Clock::now();
            std::printf("[TensorCore GEMM] M=%d N=%d K=%d: %.3f ms\n", M, N, K,
                        ms(a, b) / N_ITER);
        }
    }

    std::printf("\n=== M=1  GEMV ===\n");
    std::printf("  TensorCore  M/N/K >= 16M=1 \n");
    std::printf("   M=1batch=1 token\n");

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFree(dAh);
    cudaFree(dBh);
    return 0;
}
