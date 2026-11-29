// ============================================================================
// gemv_iq2xs.cuh —— IQ2_XS / IQ2_S / IQ3_XXS 的 GPU GEMV + 单行反量化
//
// 为什么需要：
//   GSQ-RCO-IQ2_XS 这套模型的专家权重是**混合量化**（从 GGUF 头逐层读出来）：
//     IQ2_XXS(16)  76 个张量
//     IQ2_XS (17)  27 个张量   <- 本文件的主角
//     IQ2_S  (22)  16 个张量   <- 层 8 的 down 就是它，最早失败的一层
//     IQ3_XXS(18)   1 个张量   <- blk.23.ffn_down_exps
//   旧 dispatch 只认 19(IQ1_S) / 16(IQ2_XXS)，其它一律 return false；
//   双卡 lane 路径里 forward_batch 返回 false 是**致命**的（moe_forward
//   直接 return false），所以模型在第 8 层就停了（错误标记 fb_tag_1196
//   正是串行路径的 down 分支）。
//
// 布局（全部照 ggml-common.h，CPU 侧 dequant.cpp 是逐行真值）：
//
//   BlockIQ2XS   74 字节 / 256 权重
//     uint16 d; uint8 qs[64]; uint8 scales[8];
//     每 (ib32,l) 8 个权重：q = qs[4*ib32+l] 的 16 位小端
//       grid  = iq2xs_grid[q & 511]        // 512 项 × 8 byte
//       signs = ksigns_iq2xs[q >> 9]       // 7 bit
//       db    = d * (0.5 + nibble(scales[ib32], l<2)) * 0.25
//
//   BlockIQ2S    82 字节 / 256 权重
//     uint16 d; uint8 qs[64]; uint8 qh[8]; uint8 scales[8];
//       signs = qs[32 + 4*ib32 + l]         // 后 32 字节是符号
//       idx   = qs[4*ib32+l] | ((qh[ib32] << (8-2l)) & 0x300)   // 10 bit
//       grid  = iq2s_grid[idx]              // 1024 项 × 8 byte
//       db    = d * (0.5 + nibble(scales[ib32], l<2)) * 0.25     // 与 XS 同式
//
//   BlockIQ3XXS  98 字节 / 256 权重
//     uint16 d; uint8 qs[96];
//       前 64 字节：grid 索引（每 (ib32,l) 两个字节 → 两个 4 值网格）
//       后 32 字节：8 组 × 4 字节 = 4 个 7-bit 符号索引 + 4-bit scale
//       db    = d * (0.5 + (aux32 >> 28)) * 0.5
//       grid  = iq3xxs_grid[idx]            // 256 项 × 4 byte（值域 0..62）
// ============================================================================
#pragma once

#include <cstdint>
#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

/// IQ2_XS（GGML 类型 17）：256 权重 / 74 字节
struct alignas(2) BlockIQ2XS {
    uint16_t d;
    uint8_t qs[64];      ///< 32 个 16-bit：低 9 bit = 网格索引，高 7 bit = 符号
    uint8_t scales[8];   ///< 每字节管 32 个权重：低 4 bit 给 l<2，高 4 bit 给 l>=2
};
static_assert(sizeof(BlockIQ2XS) == 74, "BlockIQ2XS must be 74 bytes");

/// IQ2_S（GGML 类型 22）：256 权重 / 82 字节
struct alignas(2) BlockIQ2S {
    uint16_t d;
    uint8_t qs[64];      ///< 前 32 字节索引，后 32 字节符号位
    uint8_t qh[8];       ///< 每子块 2 bit 高位索引
    uint8_t scales[8];   ///< 每字节两个 4-bit scale
};
static_assert(sizeof(BlockIQ2S) == 82, "BlockIQ2S must be 82 bytes");

/// IQ3_XXS（GGML 类型 18）：256 权重 / 98 字节
struct alignas(2) BlockIQ3XXS {
    uint16_t d;
    uint8_t qs[96];      ///< 前 64 字节索引，后 32 字节（符号 + scale）
};
static_assert(sizeof(BlockIQ3XXS) == 98, "BlockIQ3XXS must be 98 bytes");

constexpr int32_t kIQ2XSBlockElems = 256;
constexpr int32_t kIQ2XSBlockBytes = 74;
constexpr int32_t kIQ2SBlockElems = 256;
constexpr int32_t kIQ2SBlockBytes = 82;
constexpr int32_t kIQ3XXSBlockElems = 256;
constexpr int32_t kIQ3XXSBlockBytes = 98;

/// y = W * x，W 是 IQ2_XS 量化矩阵（行主序，每行 n_cols 个权重）
cudaError_t gemv_iq2_xs(const BlockIQ2XS* weights, const float* x, float* y,
                        int32_t n_rows, int32_t n_cols,
                        cudaStream_t stream = 0);
/// y = W * x，W 是 IQ2_S
cudaError_t gemv_iq2_s(const BlockIQ2S* weights, const float* x, float* y,
                       int32_t n_rows, int32_t n_cols,
                       cudaStream_t stream = 0);
/// y = W * x，W 是 IQ3_XXS
cudaError_t gemv_iq3_xxs(const BlockIQ3XXS* weights, const float* x, float* y,
                         int32_t n_rows, int32_t n_cols,
                         cudaStream_t stream = 0);

/// 单行反量化（供测试与 CPU 逐位比对）
cudaError_t dequant_iq2_xs_row(const BlockIQ2XS* src, float* dst,
                               int32_t n_cols, cudaStream_t stream = 0);
cudaError_t dequant_iq2_s_row(const BlockIQ2S* src, float* dst, int32_t n_cols,
                              cudaStream_t stream = 0);
cudaError_t dequant_iq3_xxs_row(const BlockIQ3XXS* src, float* dst,
                                int32_t n_cols, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace dsv41
