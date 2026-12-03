// moe_kernels.cu —— MoE 专家流水线的小 kernel（实现）
#include "cuda/moe_kernels.cuh"

#include <cmath>

namespace dsv41 {
namespace cuda {

namespace {

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ act, int32_t n,
                              float limit, int32_t do_clamp) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (do_clamp) {
        if (g > limit) g = limit;      // gate 只限上限
        if (u > limit) u = limit;      // up 双向
        if (u < -limit) u = -limit;
    }
    // silu(g) * u，和 ops.cpp 的 CPU 版同式：g / (1 + exp(-g))
    act[i] = (g / (1.0f + __expf(-g))) * u;
}

__global__ void axpy_acc_kernel(float* __restrict__ acc,
                                const float* __restrict__ src, float w,
                                int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = fmaf(w, src[i], acc[i]);
}

__global__ void zero_kernel(float* __restrict__ acc, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = 0.0f;
}

inline int32_t grid_of(int32_t n) { return (n + 255) / 256; }

}  // namespace

cudaError_t swiglu_f32(const float* gate, const float* up, float* act,
                       int32_t n, float limit, cudaStream_t stream) {
    if (n <= 0 || gate == nullptr || up == nullptr || act == nullptr) {
        return cudaErrorInvalidValue;
    }
    (void)cudaGetLastError();swiglu_kernel<<<grid_of(n), 256, 0, stream>>>(gate, up, act, n, limit,
                                                 (limit > 0.0f) ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t axpy_acc_f32(float* acc, const float* src, float w, int32_t n,
                         cudaStream_t stream) {
    if (n <= 0 || acc == nullptr || src == nullptr) {
        return cudaErrorInvalidValue;
    }
    (void)cudaGetLastError();axpy_acc_kernel<<<grid_of(n), 256, 0, stream>>>(acc, src, w, n);
    return cudaGetLastError();
}

cudaError_t zero_f32(float* acc, int32_t n, cudaStream_t stream) {
    if (n <= 0 || acc == nullptr) return cudaErrorInvalidValue;
    // 启动前先清掉**本线程更早**留下的错误状态。
    // cudaGetLastError() 返回的是线程级最近错误，不一定是这次 launch 的；
    // 不清的话，任何一次前序失败都会让后面每个 kernel 都报错（实测
    // forward_batch 的 zero_f32 报出 invalid argument，其实 launch 本身成功）。
    (void)cudaGetLastError();
    (void)cudaGetLastError();zero_kernel<<<grid_of(n), 256, 0, stream>>>(acc, n);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
