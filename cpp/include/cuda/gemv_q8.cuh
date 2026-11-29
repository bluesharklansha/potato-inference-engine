// ============================================================================
//
// ============================================================================
#pragma once

#include <cstdint>

#include "cuda_compat.hpp"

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

}  // namespace cuda
}  // namespace dsv41
