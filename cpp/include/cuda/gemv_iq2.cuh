// ============================================================================
// gemv_iq2.cuh —— IQ2_XXS / IQ2_XS 的 GPU GEMV
//
// 为什么必须补这个：
//   V4.1 的 40 层专家里，只有前 20 层是全 IQ1_S。
//   层 20-29 / 35-38 的 down 是 IQ2_XXS，层 30-34 / 39 全 IQ2_XXS。
//   实测 ExpertStream 因此只接了前 20 层（120 次 GPU），后 20 层
//   全部回退 CPU（120 次 × 439 ms = 52.7 秒）——这是端到端最大的缺口。
//
// 布局（BlockIQ2_XXS，66 字节 / 256 权重）：
//   uint16_t d;          fp16 块缩放
//   uint8_t  qs[32];     每字节一个 4-bit grid 索引（管 8 个权重）
//   uint8_t  scales[32]; 每字节管 8 个权重：低 4 bit = scale，bit4 = 符号
//
// 值 = grid[qs[g] & 0xF][i] * (d * scale * sign)
// grid 是 16 项 x 8 值的表（与 CPU 端 kQuadGrid 完全一致）。
//
// 精度：double 累加，与 CPU 路径逐位一致。
// ============================================================================
#pragma once

#include <cstdint>
#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

struct alignas(2) BlockIQ2XXS {
    uint16_t d;
    uint8_t  qs[32];
    uint8_t  scales[32];
};
static_assert(sizeof(BlockIQ2XXS) == 66, "BlockIQ2XXS must be 66 bytes");

constexpr int kIQ2XXSBlockElems = 256;
constexpr int kIQ2XXSBlockBytes = 66;

/// y = W * x，W 是 IQ2_XXS 量化矩阵（行主序，每行 n_cols 个权重）
cudaError_t gemv_iq2_xxs(const BlockIQ2XXS* weights, const float* x, float* y,
                         int32_t n_rows, int32_t n_cols,
                         cudaStream_t stream = 0);

/// 单行反量化（供测试比对）
cudaError_t dequant_iq2_xxs_row(const BlockIQ2XXS* src, float* dst,
                                int32_t n_cols, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace dsv41
