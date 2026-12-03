// ============================================================================
//
//
//
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace wmma = nvcuda::wmma;

namespace {

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

__global__ void gemv_f32(const float* __restrict__ W,
                         const float* __restrict__ x, float* __restrict__ y,
                         int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* w = W + static_cast<long long>(row) * cols;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += w[i] * x[i];
    __shared__ float s[256];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = s[0];
}

__global__ void gemv_wmma_bcast(const __half* __restrict__ W,
                                const __half* __restrict__ x,
                                float* __restrict__ y, int rows, int cols) {
    const int out0 = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (out0 >= rows) return;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    __shared__ __half a_buf[256];

    for (int k0 = 0; k0 + 16 <= cols; k0 += 16) {
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        for (int i = tid; i < 256; i += blockDim.x * blockDim.y) {
            a_buf[i] = x[k0 + (i % 16)];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, a_buf, 16);
        wmma::load_matrix_sync(fb, W + static_cast<long long>(k0) * rows + out0,
                               rows);
        wmma::mma_sync(acc, fa, fb, acc);
        __syncthreads();
    }

    __shared__ float c_buf[256];
    wmma::store_matrix_sync(c_buf, acc, 16, wmma::mem_row_major);
    __syncthreads();
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 16 && out0 + tid < rows) {
        y[out0 + tid] = c_buf[tid * 16];
    }
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("=== %s  sm_%d%d  SM %d ===\n\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount);

    const int cols = 1280;
    const int rows = 32768;

    std::vector<float> hW(static_cast<size_t>(cols) * rows, 0.01f);
    std::vector<float> hx(static_cast<size_t>(cols), 0.01f);
    std::vector<float> hy(static_cast<size_t>(rows), 0.0f);
    std::vector<__half> hWh(hW.size());
    std::vector<__half> hxh(hx.size());
    for (size_t i = 0; i < hWh.size(); ++i) hWh[i] = __float2half(hW[i]);
    for (size_t i = 0; i < hxh.size(); ++i) hxh[i] = __float2half(hx[i]);

    float *dW = nullptr, *dx = nullptr, *dy = nullptr;
    __half *dWh = nullptr, *dxh = nullptr;
    if (cudaMalloc(&dW, hW.size() * 4) != cudaSuccess ||
        cudaMalloc(&dx, hx.size() * 4) != cudaSuccess ||
        cudaMalloc(&dy, hy.size() * 4) != cudaSuccess) {
        std::printf("cudaMalloc fp32 : %s\n",
                    cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    cudaMalloc(&dWh, hWh.size() * 2);
    cudaMalloc(&dxh, hxh.size() * 2);

    cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWh, hWh.data(), hWh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dxh, hxh.data(), hxh.size() * 2, cudaMemcpyHostToDevice);

    const int N = 20;

    // A: CUDA core GEMV
    {
        gemv_f32<<<rows, 256>>>(dW, dx, dy, rows, cols);
        cudaDeviceSynchronize();
        auto a = Clock::now();
        for (int i = 0; i < N; ++i) {
            gemv_f32<<<rows, 256>>>(dW, dx, dy, rows, cols);
        }
        cudaDeviceSynchronize();
        auto b = Clock::now();
        const double t = ms(a, b) / N;
        std::printf("[A] CUDA core GEMV   %d->%d: %7.3f ms  (%.1f GB/s)\n", cols,
                    rows, t, (hW.size() * 4 / 1e9) / (t / 1000.0));
    }

    {
        cudaError_t e = cudaGetLastError();
        (void)e;
        dim3 blk(32, 1);
        dim3 grd((rows / 16 + 31) / 32, 1);
        gemv_wmma_bcast<<<grd, blk>>>(dWh, dxh, dy, rows, cols);
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("[B] launch : %s\n", cudaGetErrorString(e));
        } else {
            cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost);
            const double expect = 0.01 * 0.01 * cols;
            const double got = hy[0];
            std::printf("[B]  y[0]:  %.4f  %.4f\n", expect, got);

            auto a = Clock::now();
            for (int i = 0; i < N; ++i) {
                gemv_wmma_bcast<<<grd, blk>>>(dWh, dxh, dy, rows, cols);
            }
            cudaDeviceSynchronize();
            auto b = Clock::now();
            const double t = ms(a, b) / N;
            std::printf("[B] TensorCore GEMV  %d->%d: %7.3f ms  (fp16 %.1f GB/s)\n",
                        cols, rows, t, (hWh.size() * 2 / 1e9) / (t / 1000.0));
        }
    }

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dWh);
    cudaFree(dxh);
    return 0;
}
