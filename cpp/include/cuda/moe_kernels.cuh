// ============================================================================
// moe_kernels.cuh —— MoE 专家流水线用的小 kernel
//
// 目的：把「SwiGLU」和「按路由权重累加」从 CPU 挪到 GPU，从而
// 去掉每个专家的 2 次 D2H + 1 次 H2D + 2 次流同步。
//
// 背景（实测 DSV41_STAGE_PROF）：
//   moe_experts 2061 ms / token = 240 个专家 × 8.6 ms
//   理论下限（1.7 GiB ÷ PCIe 5.6 GB/s）= 304 ms
//   6.8 倍浪费里，很大一部分是「gate/up 结果搬回 CPU 做 swiglu、
//   再把激活搬回显存」这三次往返 + 两次同步。
// ============================================================================
#pragma once

#include <cstdint>
#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

/// act = silu(clamp(gate, max=+limit)) * clamp(up, ±limit)
///
/// 与 ops.cpp 的 CPU 版 swiglu 逐项对应（官方 model.py:843-850）：
///   up   = clamp(up,   min=-limit, max=+limit)   ← 双向
///   gate = clamp(gate, max=+limit)               ← 只上限
///   x    = F.silu(gate) * up
/// limit <= 0 时不 clamp。
cudaError_t swiglu_f32(const float* gate, const float* up, float* act,
                       int32_t n, float limit, cudaStream_t stream);

/// acc += w * src（逐元素）
cudaError_t axpy_acc_f32(float* acc, const float* src, float w, int32_t n,
                         cudaStream_t stream);

/// acc = 0
cudaError_t zero_f32(float* acc, int32_t n, cudaStream_t stream);

}  // namespace cuda
}  // namespace dsv41
