// ============================================================================
// dequant.cpp
// ============================================================================
#include "dequant.hpp"

#include "iq3xxs_tables.hpp"
#include "iq_grids.hpp"

#include <cmath>
#include <cstring>

namespace dsv41 {

namespace {

/// IQ4_NL 的 16 个固定取值（GGML 定义，属于格式的一部分）
const float kIQ4NLValues[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f,
};

/// 16 项三进制网格（IQ1_S 用；非 ggml 的 1024 项）
const int8_t kTernaryGrid[16][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0, 0, 0}, {1, 1, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 0, 0, 0},
    {0, 1, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 0, 0, 0, 0}, {1, 0, 0, 1, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 0, 0, 0}, {1, 1, 0, 1, 0, 0, 0, 0},
    {0, 0, 1, 1, 0, 0, 0, 0}, {1, 0, 1, 1, 0, 0, 0, 0},
    {0, 1, 1, 1, 0, 0, 0, 0}, {1, 1, 1, 1, 0, 0, 0, 0},
};

/// 16 项 4-bit 网格（IQ2_XXS 用；非 ggml 的 256 项）
/// 值域 -8..7 的对称量化，按 4 bit 存 8 个值
const int8_t kQuadGrid[16][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
    {-1, 0, 0, 0, 0, 0, 0, 0}, {1, -1, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0, 0, 0}, {1, 1, 0, 0, 0, 0, 0, 0},
    {-1, 1, 0, 0, 0, 0, 0, 0}, {1, -1, 1, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 0, 0, 0},
    {-1, 0, 1, 0, 0, 0, 0, 0}, {1, 1, -1, 0, 0, 0, 0, 0},
    {0, 1, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0},
    {-1, 1, 1, 0, 0, 0, 0, 0}, {1, -1, 1, 1, 0, 0, 0, 0},
};

/// GGML 的 6-bit scale/min 解包（Q4_K/Q5_K 共用同一套位切片）
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>(((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4));
    }
}

}  // namespace

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? std::nanf("") : INFINITY;
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

void dequant_f32(const float* src, float* dst, int32_t n) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}

void dequant_bf16(const uint16_t* src, float* dst, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&dst[i], &bits, 4);
    }
}

void dequant_q8_0(const BlockQ8_0* src, float* dst, int32_t n) {
    const int32_t nb = n / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = half_to_float(src[b].d);
        for (int32_t i = 0; i < 32; ++i) {
            dst[static_cast<int64_t>(b) * 32 + i] =
                static_cast<float>(src[b].qs[i]) * d;
        }
    }
}

void dequant_q5_k(const BlockQ5_K* src, float* dst, int32_t n) {
    // GGML block_q5_K：每块 256 权重，分 8 个 32 权重的子块
    //   每子块有自己的 6-bit d 和 6-bit m
    //   值 = d * q  - m * max
    //   q 是低 4 bit (qs) + 高 1 bit (qh)
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ5_K& blk = src[b];
        const float d = half_to_float(blk.d);
        const float min = half_to_float(blk.dmin);

        const uint8_t* ql = blk.qs;
        const uint8_t* qh = blk.qh;
        float* y = dst + static_cast<int64_t>(b) * 256;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int32_t j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blk.scales, &sc, &m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = min * static_cast<float>(m);
            get_scale_min_k4(is + 1, blk.scales, &sc, &m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = min * static_cast<float>(m);

            for (int32_t l = 0; l < 32; ++l) {
                const uint8_t hi = (qh[l] & u1) ? 16 : 0;
                y[j + l] = d1 * static_cast<float>(
                                      (ql[l] & 0x0F) + hi) - m1;
            }
            for (int32_t l = 0; l < 32; ++l) {
                const uint8_t hi = (qh[l] & u2) ? 16 : 0;
                y[j + 32 + l] = d2 * static_cast<float>(
                                            (ql[l] >> 4) + hi) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_q6_k(const BlockQ6_K* src, float* dst, int32_t n) {
    // GGML block_q6_K：每块 256 权重，分 2 个 128 权重的半块，
    // 每半块再分 4 个 32 权重的子块，共 16 个 int8 scale
    //
    // 精确对齐 ggml 的 dequantize_row_q6_K：
    //   ql: 低 4 bit，qh: 高 2 bit
    //   每 32 个权重用同一个 scale
    //   值 = d * scale * (q - 32)
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ6_K& blk = src[b];
        const float d = half_to_float(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        float* y = dst + static_cast<int64_t>(b) * 256;

        for (int32_t ib = 0; ib < 256; ib += 128) {
            for (int32_t l = 0; l < 32; ++l) {
                const int32_t is = l / 16;
                const int8_t q1 = static_cast<int8_t>(
                    (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>(
                    (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>(
                    (ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>(
                    (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

                y[ib + l + 0] = d * static_cast<float>(sc[is + 0]) *
                                static_cast<float>(q1);
                y[ib + l + 32] = d * static_cast<float>(sc[is + 2]) *
                                 static_cast<float>(q2);
                y[ib + l + 64] = d * static_cast<float>(sc[is + 4]) *
                                 static_cast<float>(q3);
                y[ib + l + 96] = d * static_cast<float>(sc[is + 6]) *
                                 static_cast<float>(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/// IQ3_XXS（GGML 类型 18）：98 字节 / 256 元素，3.0625 bpw
///
/// 对照 llama.cpp 的 dequantize_row_iq3_xxs：
///   qs[0..63]   64 个 8-bit 网格索引
///   qs[64..95]  32 字节 "scales_and_signs"，每 4 字节一组（共 8 组）
///     组内 aux32：bit 0-6 / 7-13 / 14-20 / 21-27 <- 4 个 7-bit 符号索引
///                 bit 28-31                      <- 4-bit scale
///   db = d * (0.5 + scale) * 0.5
///   值 = db * grid4[j] * (signs & kMaskIQ2XS[j] ? -1 : 1)
///
/// 注意 grid 是 uint32，按字节从低到高取 4 个值（每值 0..4）。
void dequant_iq3_xxs(const BlockIQ3XXS* src, float* dst, int32_t n) {
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ3XXS& blk = src[b];
        const float d = half_to_float(blk.d);

        const uint8_t* qs = blk.qs;
        const uint8_t* scales_and_signs = qs + 64;

        float* y = dst + static_cast<int64_t>(b) * 256;

        for (int32_t ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32 = 0;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);

            const float db =
                d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;

            for (int32_t l = 0; l < 4; ++l) {
                const uint8_t signs =
                    ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];

                const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
                const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];

                for (int32_t j = 0; j < 4; ++j) {
                    const float v1 =
                        static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float v2 =
                        static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    const bool n1 = (signs & kMaskIQ2XS[j + 0]) != 0;
                    const bool n2 = (signs & kMaskIQ2XS[j + 4]) != 0;
                    y[j + 0] = db * v1 * (n1 ? -1.0f : 1.0f);
                    y[j + 4] = db * v2 * (n2 ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dequant_iq1_s(const BlockIQ1S* src, float* dst, int32_t n) {
    // 严格按 ggml 的 dequantize_row_iq1_s。
    //
    // 原实现用 16 项小网格 + 4 bit 索引 + 整数 delta，
    // 与 ggml 的 2048 项网格 + 11 bit 索引 + ±0.125 delta 完全不等价。
    // IQ1_S 占 72.51 GiB（总权重 63.6%），这个错误影响全部专家的 gate/up。
    //
    // 结构对应：BlockIQ1S.scales[8] == ggml 的 qh[8]（都是 uint16_t）
    //           BlockIQ1S.qs[32]     == ggml 的 qs[32]
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ1S& blk = src[b];
        const float d = half_to_float(blk.d);
        float* y = dst + static_cast<int64_t>(b) * 256;
        const uint8_t* qs = blk.qs;
        const uint16_t* qh = blk.scales;

        for (int32_t ib = 0; ib < 8; ++ib) {
            // dl = d * (2*scale_field + 1)，scale_field 是 bits [12..14]
            const float dl =
                d * static_cast<float>(2 * ((qh[ib] >> 12) & 7) + 1);
            // delta 的符号在 bit15
            const float delta = (qh[ib] & 0x8000) ? -kIQ1SDelta : kIQ1SDelta;

            for (int32_t l = 0; l < 4; ++l) {
                // 11 bit 索引：qs[ib*4 + l] | (((qh[ib] >> 3*l) & 7) << 8)
                const int32_t idx =
                    static_cast<int32_t>(qs[ib * 4 + l]) |
                    (static_cast<int32_t>((qh[ib] >> (3 * l)) & 7) << 8);
                const int8_t* grid =
                    reinterpret_cast<const int8_t*>(&kIQ1SGrid[idx]);
                float* yb = y + (ib * 32 + l * 8);
                for (int32_t j = 0; j < 8; ++j) {
                    yb[j] = dl * (static_cast<float>(grid[j]) + delta);
                }
            }
        }
    }
}

void dequant_iq2_xxs(const BlockIQ2_XXS* src, float* dst, int32_t n) {
    // 严格按 ggml 的 dequantize_row_iq2_xxs。
    //
    // 原实现用 16 项小网格 + 4 bit 索引 + 自制的 scale/sign 拆分，
    // 与 ggml 的 256 项网格 + 8 bit 索引 + ksigns 查表 完全不等价。
    // IQ2_XXS 占 34.80 GiB（总权重 30.5%），影响全部专家的 down。
    //
    // 数据布局：块内 64 字节连续（ggml 的 uint16_t qs[32]，
    // 引擎拆成 qs[32] + scales[32] 但内存连续）。
    // 这里直接按字节指针读，不依赖结构体成员名。
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ2_XXS& blk = src[b];
        const float d = half_to_float(blk.d);
        float* y = dst + static_cast<int64_t>(b) * 256;
        // 66 字节块里，d 占前 2 字节，后面 64 字节是 qs
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&blk) + 2;

        for (int32_t ib32 = 0; ib32 < 8; ++ib32) {
            // 步长必须是 **8 字节**，不是 4。
            //
            // ggml 的原始实现（ggml-quants.c:2488）：
            //     memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));
            // 而 block_iq2_xxs.qs 的类型是 uint16_t[QK_K/8]，
            // 所以 `+4*ib32` 是 **uint16 单位** = 8 字节。
            // 8 组 x 8 字节 = 64 字节，正好是 d 之后的全部数据。
            //
            // 这里原来写成 qs + 4*ib32（qs 是 uint8_t*），步长只有 4 字节，
            // 八组窗口互相重叠一半，解码结果与官方零相关
            // （实测 rel_L2=1.26、corr=+0.15）。
            const uint8_t* aux8 = qs + 8 * ib32;              // 8 字节
            uint32_t aux32[2];
            std::memcpy(aux32, aux8, 8);

            // db = d * (0.5 + (aux32[1] >> 28)) * 0.25
            const float db =
                d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;

            for (int32_t l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                    &kIQ2XXSGrid[aux8[l]]);
                const uint8_t signs =
                    ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                float* yb = y + (ib32 * 32 + l * 8);
                for (int32_t j = 0; j < 8; ++j) {
                    const float sign = (signs & (1u << j)) ? -1.0f : 1.0f;
                    yb[j] = db * static_cast<float>(grid[j]) * sign;
                }
            }
        }
    }
}

void dequant_iq2_xs(const BlockIQ2_XS* src, float* dst, int32_t n) {
    // 每块 256 权重 / 74 字节：
    //   qs[64]:     32 个 uint16 grid 索引（每索引管 8 个权重）
    //   scales[8]:  8 个 scale 字节（每字节管 32 个权重）
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ2_XS& blk = src[b];
        const float d = half_to_float(blk.d);
        float* y = dst + static_cast<int64_t>(b) * 256;

        // 按 ggml 的 dequantize_row_iq2_xs：
        //   q   = qs[4*ib32 + l]  (uint16)
        //   grid  = iq2xs_grid[q & 511]      // 9 bit, 512 项
        //   signs = ksigns_iq2xs[q >> 9]     // 7 bit
        //   db[k] = d * (0.5 + (scales[ib32] >> (4*k) & 0xf)) * 0.25
        //   y[j]  = db[l/2] * grid[j] * (signs & (1<<j) ? -1 : 1)
        //
        // 旧实现有三处错：4 bit 索引（应 9 bit）、16 项假表 kQuadGrid
        // （应 512 项 iq2xs_grid）、缺 0.5+... 与 0.25 因子。
        for (int32_t ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc_byte = blk.scales[ib32];
            const float db0 =
                d * (0.5f + static_cast<float>(sc_byte & 0x0F)) * 0.25f;
            const float db1 =
                d * (0.5f + static_cast<float>(sc_byte >> 4)) * 0.25f;

            for (int32_t l = 0; l < 4; ++l) {
                // 读 uint16 索引（小端）
                const int32_t qo = (ib32 * 4 + l) * 2;
                const uint16_t q = static_cast<uint16_t>(blk.qs[qo]) |
                                   (static_cast<uint16_t>(blk.qs[qo + 1]) << 8);
                const int32_t grid_idx = q & 511;
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                const float db = (l < 2) ? db0 : db1;

                const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                    &iq2xs_grid[grid_idx]);
                float* yb = y + (ib32 * 32 + l * 8);
                for (int32_t j = 0; j < 8; ++j) {
                    const float sgn = (signs & (1u << j)) ? -1.0f : 1.0f;
                    yb[j] = db * static_cast<float>(grid[j]) * sgn;
                }
            }
        }
    }
}

namespace {

/// iq2s_grid / iq3s_grid 存的是「8 个 4-bit 值打包进一个整数」，
/// 按字节从低到高取，每个字节装 2 个值。
inline void unpack_grid_u64(uint64_t g, float* out8) {
    for (int j = 0; j < 8; ++j) {
        out8[j] = static_cast<float>((g >> (8 * j)) & 0xFF);
    }
}

inline void unpack_grid_u32(uint32_t g, float* out4) {
    for (int j = 0; j < 4; ++j) {
        out4[j] = static_cast<float>((g >> (8 * j)) & 0xFF);
    }
}

}  // namespace

void dequant_iq4_xs(const BlockIQ4XS* src, float* dst, int32_t n) {
    // 对应 ggml dequantize_row_iq4_xs
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ4XS& blk = src[b];
        const float d = half_to_float(blk.d);
        const uint8_t* qs = blk.qs;
        float* y = dst + static_cast<int64_t>(b) * 256;

        for (int32_t ib = 0; ib < 8; ++ib) {
            const int32_t ls =
                ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                (((blk.scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int32_t j = 0; j < 16; ++j) {
                y[j + 0] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xF]);
                y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
            }
            y += 32;
            qs += 16;
        }
    }
}

void dequant_iq2_s(const BlockIQ2S* src, float* dst, int32_t n) {
    // 对应 ggml dequantize_row_iq2_s
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ2S& blk = src[b];
        const float d = half_to_float(blk.d);

        const uint8_t* qs = blk.qs;
        const uint8_t* qh = blk.qh;
        const uint8_t* signs = blk.qs + 32;   // QK_K/8 = 32
        float* y = dst + static_cast<int64_t>(b) * 256;

        for (int32_t ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 =
                d * (0.5f + static_cast<float>(blk.scales[ib32] & 0xF)) * 0.25f;
            const float db1 =
                d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f;

            for (int32_t l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                const int32_t idx =
                    static_cast<int32_t>(qs[l]) |
                    (static_cast<int32_t>(
                         (qh[ib32] << (8 - 2 * l)) & 0x300));
                const uint64_t g = iq2s_grid[idx];
                for (int32_t j = 0; j < 8; ++j) {
                    const float gv =
                        static_cast<float>((g >> (8 * j)) & 0xFF);
                    const bool neg = (signs[l] & kMaskIQ2XS[j]) != 0;
                    y[j] = dl * gv * (neg ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequant_iq3_s(const BlockIQ3S* src, float* dst, int32_t n) {
    // 对应 ggml dequantize_row_iq3_s
    const int32_t nb = n / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockIQ3S& blk = src[b];
        const float d = half_to_float(blk.d);

        const uint8_t* qs = blk.qs;
        const uint8_t* qh = blk.qh;
        const uint8_t* signs = blk.signs;
        float* y = dst + static_cast<int64_t>(b) * 256;

        for (int32_t ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 =
                d * (1.0f + 2.0f * static_cast<float>(blk.scales[ib32 / 2] & 0xF));
            const float db2 =
                d * (1.0f + 2.0f * static_cast<float>(blk.scales[ib32 / 2] >> 4));

            // 前 32 个元素用 db1
            for (int32_t l = 0; l < 4; ++l) {
                const int32_t idx1 =
                    static_cast<int32_t>(qs[2 * l + 0]) |
                    (static_cast<int32_t>((qh[0] << (8 - 2 * l)) & 256));
                const int32_t idx2 =
                    static_cast<int32_t>(qs[2 * l + 1]) |
                    (static_cast<int32_t>((qh[0] << (7 - 2 * l)) & 256));
                const uint32_t g1 = iq3s_grid[idx1];
                const uint32_t g2 = iq3s_grid[idx2];
                for (int32_t j = 0; j < 4; ++j) {
                    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                    const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                    const bool n1 = (signs[l] & kMaskIQ2XS[j + 0]) != 0;
                    const bool n2 = (signs[l] & kMaskIQ2XS[j + 4]) != 0;
                    y[j + 0] = db1 * v1 * (n1 ? -1.0f : 1.0f);
                    y[j + 4] = db1 * v2 * (n2 ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;

            // 后 32 个元素用 db2
            for (int32_t l = 0; l < 4; ++l) {
                const int32_t idx1 =
                    static_cast<int32_t>(qs[2 * l + 0]) |
                    (static_cast<int32_t>((qh[1] << (8 - 2 * l)) & 256));
                const int32_t idx2 =
                    static_cast<int32_t>(qs[2 * l + 1]) |
                    (static_cast<int32_t>((qh[1] << (7 - 2 * l)) & 256));
                const uint32_t g1 = iq3s_grid[idx1];
                const uint32_t g2 = iq3s_grid[idx2];
                for (int32_t j = 0; j < 4; ++j) {
                    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                    const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                    const bool n1 = (signs[l] & kMaskIQ2XS[j + 0]) != 0;
                    const bool n2 = (signs[l] & kMaskIQ2XS[j + 4]) != 0;
                    y[j + 0] = db2 * v1 * (n1 ? -1.0f : 1.0f);
                    y[j + 4] = db2 * v2 * (n2 ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

namespace {

/// E8M0 指数 -> fp32（结果已减半，与 MXFP4 的 E2M1 值表约定配套）
///
/// 逐行对应 ggml 的 ggml_e8m0_to_fp32_half：
///   x < 2  : bits = 0x00200000 << x     （2^-128 与 2^-127 的非规格化）
///   x >= 2 : bits = (x - 1) << 23       （0.5 * 2^(x-127) = 2^(x-128)）
inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = static_cast<uint32_t>(x - 1) << 23;
    }
    float r;
    std::memcpy(&r, &bits, sizeof(float));
    return r;
}

}  // namespace

void dequant_mxfp4(const BlockMXFP4* src, float* dst, int32_t n) {
    const int32_t nb = n / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = e8m0_to_fp32_half(src[b].e);
        const uint8_t* qs = src[b].qs;
        float* y = dst + static_cast<int64_t>(b) * 32;
        for (int32_t j = 0; j < 16; ++j) {
            // 低半字节在前半 16 个，高半字节在后半 16 个
            y[j + 0] = static_cast<float>(kvalues_fp4[qs[j] & 0x0F]) * d;
            y[j + 16] = static_cast<float>(kvalues_fp4[qs[j] >> 4]) * d;
        }
    }
}

void dequant_q2_0(const BlockQ2_0* src, float* dst, int32_t n) {
    // 逐位对应 ggml 的 dequantize_row_q2_0
    const int32_t nb = n / 64;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = half_to_float(src[b].d);
        const uint8_t* qs = src[b].qs;
        float* y = dst + static_cast<int64_t>(b) * 64;
        for (int32_t j = 0; j < 64; ++j) {
            const int32_t byte_index = j >> 2;
            const int32_t bit_offset = (j & 3) * 2;
            const uint8_t q = static_cast<uint8_t>(
                (qs[byte_index] >> bit_offset) & 0x03);
            y[j] = static_cast<float>(static_cast<int32_t>(q) - 1) * d;
        }
    }
}

void dequant_iq4_nl(const BlockIQ4NL* src, float* dst, int32_t n) {
    const int32_t nb = n / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = half_to_float(src[b].d);
        float* y = dst + static_cast<int64_t>(b) * 32;
        for (int32_t j = 0; j < 16; ++j) {
            const uint8_t byte = src[b].qs[j];
            y[j] = kIQ4NLValues[byte & 0x0F] * d;
            y[j + 16] = kIQ4NLValues[byte >> 4] * d;
        }
    }
}

int32_t block_elems_of(int32_t tid) {
    switch (tid) {
        case 0:  return 1;    // F32
        case 1:  return 1;    // F16
        case 30: return 1;    // BF16
        case 8:  return 32;   // Q8_0
        case 20: return 32;   // IQ4_NL
        case 10: return 256;  // Q2_K
        case 11: return 256;  // Q3_K
        case 12: return 256;  // Q4_K
        case 13: return 256;  // Q5_K
        case 14: return 256;  // Q6_K
        case 16: return 256;  // IQ2_XXS
        case 17: return 256;  // IQ2_XS
        case 18: return 256;  // IQ3_XXS
        case 19: return 256;  // IQ1_S
        case 21: return 256;  // IQ3_S
        case 22: return 256;  // IQ2_S
        case 23: return 256;  // IQ4_XS
        case 39: return 32;   // MXFP4
        case 42: return 64;   // Q2_0（块 64，非 256）
        default: return 0;
    }
}

bool dequant_compatible(int32_t tid, int32_t n) {
    const int32_t be = block_elems_of(tid);
    return be > 0 && n > 0 && (n % be) == 0;
}

bool dequant_by_type(int32_t tid, const void* src, float* dst, int32_t n) {
    if (!src || !dst || !dequant_compatible(tid, n)) return false;
    switch (tid) {
        case 0:
            dequant_f32(static_cast<const float*>(src), dst, n);
            return true;
        case 30:
            dequant_bf16(static_cast<const uint16_t*>(src), dst, n);
            return true;
        case 8:
            dequant_q8_0(static_cast<const BlockQ8_0*>(src), dst, n);
            return true;
        case 13:
            dequant_q5_k(static_cast<const BlockQ5_K*>(src), dst, n);
            return true;
        case 14:
            dequant_q6_k(static_cast<const BlockQ6_K*>(src), dst, n);
            return true;
        case 16:
            dequant_iq2_xxs(static_cast<const BlockIQ2_XXS*>(src), dst, n);
            return true;
        case 17:
            dequant_iq2_xs(static_cast<const BlockIQ2_XS*>(src), dst, n);
            return true;
        case 39:
            dequant_mxfp4(static_cast<const BlockMXFP4*>(src), dst, n);
            return true;
        case 21:
            dequant_iq3_s(static_cast<const BlockIQ3S*>(src), dst, n);
            return true;
        case 22:
            dequant_iq2_s(static_cast<const BlockIQ2S*>(src), dst, n);
            return true;
        case 23:
            dequant_iq4_xs(static_cast<const BlockIQ4XS*>(src), dst, n);
            return true;
        case 42:   // Q2_0（GSQ-RCO，块 64）
            dequant_q2_0(static_cast<const BlockQ2_0*>(src), dst, n);
            return true;
        case 18:
            dequant_iq3_xxs(static_cast<const BlockIQ3XXS*>(src), dst, n);
            return true;
        case 19:
            dequant_iq1_s(static_cast<const BlockIQ1S*>(src), dst, n);
            return true;
        case 20:
            dequant_iq4_nl(static_cast<const BlockIQ4NL*>(src), dst, n);
            return true;
        default:
            return false;
    }
}

}  // namespace dsv41
