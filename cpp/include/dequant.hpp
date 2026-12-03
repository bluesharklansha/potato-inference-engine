// ============================================================================
// dequant.hpp —— GGML 量化解码（CPU 参考实现）
//
// 覆盖 UD-IQ1_S 实际用到的全部类型。实测分布（解析三个 tensor 分片）：
//
//   F32       571 个   0.44 GiB   norm / bias
//   Q6_K      220 个   4.59 GiB   注意力投影、嵌入、LM head
//   IQ1_S      88 个  72.51 GiB   专家（gate/up）
//   Q5_K       65 个   1.05 GiB   注意力部分
//   Q8_0       39 个   0.46 GiB   其他
//   IQ2_XXS    32 个  34.80 GiB   专家（down）
//   BF16       27 个   0.12 GiB   少量
//
// **没有 fp8**。我之前担心 wkv/wq_b 是 E4M3，实测是 Q6_K。
//
// 所有块结构严格按 GGML 定义。每种的字节数与块大小已在
// gguf_loader.cpp 的 GGML_TYPES 里登记过，这里给出反量化公式。
//
// 重要局限：IQ1_S / IQ2_XXS 用的是小型网格表（16 / 16 项），
// 不是 ggml 的 1024 / 256 项拟合表。结构正确，数值不等价。
// Q6_K / Q5_K / Q8_0 / F32 / BF16 是精确实现，与 ggml 一致。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

// ---------------------------------------------------------------------------
// 块结构。全部严格按 GGML 定义，字节数用 static_assert 锁死。
// ---------------------------------------------------------------------------

/// Q8_0: 32 权重 / 34 字节
struct BlockQ8_0 {
    uint16_t d;        // fp16 块缩放
    int8_t   qs[32];   // 32 个 int8
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

/// Q5_K: 256 权重 / 176 字节
///
/// 8 个 32 权重的子块，每子块有 6-bit d 与 6-bit m。
/// 值 = d_sub * q - m_sub * dmin，q 占 5 bit（低 4 在 qs、高 1 在 qh）。
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];   // 8 个 6-bit d + 8 个 6-bit m 打包
    uint8_t  qh[32];       // 高 1 bit
    uint8_t  qs[128];      // 低 4 bit
};
static_assert(sizeof(BlockQ5_K) == 176, "Q5_K block must be 176 bytes");

/// Q6_K: 256 权重 / 210 字节
///
/// 2 个 128 半块，每半块 4 个 32 子块共用 int8 scale，共 16 个。
/// 值 = d * scale * (q - 32)，q 占 6 bit（低 4 在 ql、高 2 在 qh）。
struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "Q6_K block must be 210 bytes");

/// IQ1_S: 256 权重 / 50 字节
///
/// 值 = 网格值 * 符号 * d。
/// 本项目用 16 项小网格（非 ggml 的 1024 项拟合表），结构正确、数值不等价。
struct BlockIQ1S {
    uint16_t d;
    uint8_t  qs[32];       // 32 B，每字节 8 个 1-bit 符号
    uint16_t scales[8];    // 8 个 2-bit 网格索引 + 符号位
};
static_assert(sizeof(BlockIQ1S) == 50, "IQ1_S block must be 50 bytes");

/// IQ2_XXS: 256 权重 / 66 字节
///
/// 32 组，每组 8 个权重。
/// 值 = grid[qs[g] & 0xF][i] * (d * scale * sign)
struct BlockIQ2_XXS {
    uint16_t d;
    uint8_t  qs[32];       // 每组一个 4-bit grid 索引
    uint8_t  scales[32];   // 低 4 bit = scale, bit4 = 符号
};

/// IQ3_XXS: 3.0625 bpw（GGML 类型 18，98 字节 / 256 元素）
///
/// 对标 llama.cpp 的 block_iq3_xxs：
///   typedef struct { ggml_half d; uint8_t qs[3*QK_K/8]; }
///   QK_K = 256 -> qs[96]，合计 98 字节。
///
/// qs 的前 64 字节是网格索引，后 32 字节是「scale + 符号」，
/// 每 4 字节一组（共 8 组，对应 8 个 32 元素小组）：
///   bit 0-6 / 7-13 / 14-20 / 21-27  <- 4 个 7-bit 符号索引
///   bit 28-31                       <- 4-bit scale
///
/// 值 = d * (0.5 + scale) * 0.5 * grid[idx][j] * sign
///
/// 校验：blk.23.ffn_down_exps (2304x5120x384) = 1734082560 字节
///       = 17694720 块 x 98 字节，与实测完全吻合。
struct BlockIQ3XXS {
    uint16_t d;
    uint8_t  qs[96];
};
static_assert(sizeof(BlockIQ3XXS) == 98, "IQ3_XXS block must be 98 bytes");
static_assert(sizeof(BlockIQ2_XXS) == 66, "IQ2_XXS block must be 66 bytes");

/// IQ2_XS: 256 权重 / 74 字节
struct BlockIQ2_XS {
    uint16_t d;
    uint8_t  qs[64];       // 32 个 16-bit grid 索引
    uint8_t  scales[8];    // 8 个 scale 字节
};
static_assert(sizeof(BlockIQ2_XS) == 74, "IQ2_XS block must be 74 bytes");

// ---------------------------------------------------------------------------
// GSQ-RCO 用到的三档 IQ 量化。
// 结构与公式严格按 ggml-common.h / ggml-quants.c。
// 码本表在 iq_grids.hpp（自动生成）。
// ---------------------------------------------------------------------------

/// IQ4_XS: 256 权重 / 136 字节
///
///   d        fp16 块缩放
///   scales_h uint16_t  8 个 32-元素子块的高 4 bit
///   scales_l 4 字节     低 4 bit（每字节两个子块）
///   qs[128]  每字节两个 4-bit 索引
///
/// 值 = d * (ls - 32) * kvalues_iq4nl[q]
struct BlockIQ4XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockIQ4XS) == 136, "IQ4_XS block must be 136 bytes");

/// IQ2_S: 256 权重 / 82 字节
///
///   d        fp16
///   qs[64]   前 32 字节是码本索引，后 32 字节（QK_K/8）是符号位
///   qh[8]    每个子块的高 2 bit 索引
///   scales[8] 每字节两个 4-bit scale
///
/// 值 = d * (0.5 + (scale & 0xF)) * 0.25 * grid[q] * sign
struct BlockIQ2S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
static_assert(sizeof(BlockIQ2S) == 82, "IQ2_S block must be 82 bytes");

/// IQ3_S: 256 权重 / 110 字节
///
///   d        fp16
///   qs[64]   3-bit 索引的低位
///   qh[8]    高 1 bit
///   signs[32] 符号位
///   scales[4] 每字节两个 4-bit scale（IQ3S_N_SCALE = QK_K/64 = 4）
///
/// 值 = d * (1 + 2*scale) * grid[q] * sign
///   注意 scale 的公式与 IQ2_S 不同（这里没有 0.25 因子）
struct BlockIQ3S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
static_assert(sizeof(BlockIQ3S) == 110, "IQ3_S block must be 110 bytes");

/// MXFP4: 32 权重 / 17 字节（GGML 类型 39，UD-IQ3_XXS 用）
///
///   e        E8M0 指数（不是 fp16！）
///   qs[16]   每字节两个 4-bit E2M1 索引
///
/// 值 = kvalues_fp4[q] * e8m0_to_fp32_half(e)
///
/// **注意**：scale 不是 fp16，而是纯指数（E8M0），
/// 还原要按 IEEE754 位模式拼，不能当成 half 解释。
struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17, "MXFP4 block must be 17 bytes");

/// Q2_0: 64 权重 / 18 字节（GGML 类型 42，GSQ-RCO 用）
///
/// 严格按 ggml 定义（third_party/llama.cpp/ggml/）：
///   ggml-common.h:  #define QK2_0 64
///                   struct { ggml_half d; uint8_t qs[QK2_0/4]; }
///   ggml-quants.c:  y[j] = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d
///
/// 即 2-bit 索引映射到 {-1, 0, +1, +2}。
/// **块大小是 64 而非 256**，GSQ-RCO 里一个 256 元素行块 = 4 个 Q2_0 块。
struct BlockQ2_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ2_0) == 18, "Q2_0 block must be 18 bytes");

/// IQ4_NL: 32 权重 / 18 字节（engram 用）
struct BlockIQ4NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4NL) == 18, "IQ4_NL block must be 18 bytes");

// ---------------------------------------------------------------------------
// 反量化接口
//
// 全部是「一行 n 个权重」的接口：src 指向该行的块起点，
// dst 长度 n。n 必须是块大小的整数倍。
// ---------------------------------------------------------------------------

/// fp16 -> float（共享工具）
float half_to_float(uint16_t h);

/// F32 直通（仅拷贝）
void dequant_f32(const float* src, float* dst, int32_t n);
/// BF16 -> float
void dequant_bf16(const uint16_t* src, float* dst, int32_t n);
/// Q8_0
void dequant_q8_0(const BlockQ8_0* src, float* dst, int32_t n);
/// Q5_K
void dequant_q5_k(const BlockQ5_K* src, float* dst, int32_t n);
/// Q6_K（精确实现，与 ggml 一致）
void dequant_q6_k(const BlockQ6_K* src, float* dst, int32_t n);
/// IQ1_S（16 项网格，非 ggml 的 1024 项）
void dequant_iq1_s(const BlockIQ1S* src, float* dst, int32_t n);
/// IQ2_XXS（16 项网格，非 ggml 的 256 项）
void dequant_iq2_xxs(const BlockIQ2_XXS* src, float* dst, int32_t n);
/// IQ2_XS
void dequant_iq2_xs(const BlockIQ2_XS* src, float* dst, int32_t n);
/// IQ4_XS（精确实现，用 ggml 的 kvalues_iq4nl 表）
void dequant_iq4_xs(const BlockIQ4XS* src, float* dst, int32_t n);
/// IQ2_S（精确实现，用 ggml 的 iq2s_grid 码本）
void dequant_iq2_s(const BlockIQ2S* src, float* dst, int32_t n);
/// IQ3_S（精确实现，用 ggml 的 iq3s_grid 码本）
void dequant_iq3_xxs(const BlockIQ3XXS* src, float* dst, int32_t n);
void dequant_iq3_s(const BlockIQ3S* src, float* dst, int32_t n);
/// MXFP4（精确实现，E8M0 指数 + E2M1 值表）
void dequant_mxfp4(const BlockMXFP4* src, float* dst, int32_t n);
/// Q2_0（精确实现，与 ggml 一致）
void dequant_q2_0(const BlockQ2_0* src, float* dst, int32_t n);
/// IQ4_NL（精确实现，16 个固定值）
void dequant_iq4_nl(const BlockIQ4NL* src, float* dst, int32_t n);

/// 按 GgmlType id 分派的反量化。
///
/// src 是原始字节指针，dst 长度 n，n 必须是该类型的块大小整数倍。
/// 未知类型返回 false 且不写 dst。
bool dequant_by_type(int32_t ggml_type_id, const void* src, float* dst,
                     int32_t n);

/// 校验：(type_id, n) 组合是否合法（n 是块大小整数倍）
bool dequant_compatible(int32_t ggml_type_id, int32_t n);

/// 该类型每块有多少元素
int32_t block_elems_of(int32_t ggml_type_id);

}  // namespace dsv41
