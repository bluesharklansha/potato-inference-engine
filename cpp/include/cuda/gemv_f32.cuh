// ============================================================================
// gemv_f32.cuh —— F32 / BF16 的 GPU GEMV
//
// 为什么需要：
//   MoE 的 gate_inp 是 F32（5120 x 384），单层 7.86 MB。
//   它不支持量化 GEMV，所以每 token 要在 CPU 上跑 40 次完整点积，
//   实测占端到端耗时的 20 秒左右（26 秒里的绝大部分）。
//
//   F32/BF16 不需要反量化，GPU 上就是纯乘加，比量化格式更简单。
//
// 精度：
//   double 累加 + double 归约，与 CPU 路径逐位一致。
// ============================================================================
#pragma once

#include <cstdint>
#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

/// y = W * x，W 是 F32 行主序 [n_rows, n_cols]
cudaError_t gemv_f32(const float* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream = 0);

/// y = W * x，W 是 BF16 行主序
cudaError_t gemv_bf16(const uint16_t* weights, const float* x, float* y,
                      int32_t n_rows, int32_t n_cols,
                      cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace dsv41
