// ============================================================================
// gemv_f32.cu
// ============================================================================
#include "cuda/gemv_f32.cuh"

namespace dsv41 {
namespace cuda {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(bits);
}

/// 每 block 处理一行，blockDim 线程沿列归约
__global__ void gemv_f32_kernel(const float* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y, int32_t n_rows,
                                int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const float* wr = w + static_cast<int64_t>(row) * n_cols;

    double acc = 0.0;
    for (int32_t i = threadIdx.x; i < n_cols; i += blockDim.x) {
        acc += static_cast<double>(wr[i]) * static_cast<double>(x[i]);
    }

    __shared__ double sdata[256];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = static_cast<float>(sdata[0]);
}

__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ w,
                                 const float* __restrict__ x,
                                 float* __restrict__ y, int32_t n_rows,
                                 int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const uint16_t* wr = w + static_cast<int64_t>(row) * n_cols;

    double acc = 0.0;
    for (int32_t i = threadIdx.x; i < n_cols; i += blockDim.x) {
        acc += static_cast<double>(bf16_to_f32(wr[i])) *
               static_cast<double>(x[i]);
    }

    __shared__ double sdata[256];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = static_cast<float>(sdata[0]);
}

}  // namespace

cudaError_t gemv_f32(const float* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    gemv_f32_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows, n_cols);
    return cudaGetLastError();
}

cudaError_t gemv_bf16(const uint16_t* weights, const float* x, float* y,
                      int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    gemv_bf16_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows, n_cols);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
