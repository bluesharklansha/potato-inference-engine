// ============================================================================
//
// ============================================================================
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace dsv41 {
namespace cuda {

///
struct alignas(2) BlockQ8_0G {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0G) == 34, "Q8_0 block must be 34 bytes");

cudaError_t gemv_q8_0(const BlockQ8_0G* weights, const float* x, float* y,
                      int32_t n_rows, int32_t n_cols,
                      cudaStream_t stream = 0);

/// x-batched Q8_0：一批 n_tok 个 token 共用同一份权重，权重流量降为 1/T。
///   x 布局 [n_tok][n_cols]，y 布局 [n_tok][n_rows]
/// 每个 (token,row,acc) 的累加次序与 gemv_q8_0 一致 -> 逐位相同。
cudaError_t gemv_q8_0_batched(const BlockQ8_0G* weights, const float* x,
                              float* y, int32_t n_rows, int32_t n_cols,
                              int32_t n_tok, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace dsv41
