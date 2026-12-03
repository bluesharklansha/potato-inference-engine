// cpu_stream_iq2.cpp -- IQ2_XS / IQ2_S / IQ3_XXS / IQ2_XXS 的融合 GEMV
//
// === 为什么需要 ===
//
// GSQ-RCO-IQ2_XS 这套模型的专家权重是**混合量化**（从 GGUF 头逐层读出来，
// 见 tools/list_types.py 的统计）：
//     IQ2_XXS(16)  76 个张量   <- 主力，gate/up/down 都有
//     IQ2_XS (17)  27 个张量
//     IQ2_S  (22)  16 个张量
//     IQ3_XXS(18)   1 个张量   <- blk.23.ffn_down_exps
//
// 这些类型在 cpu_stream_matvec 里原本一律落到通用路径：
//   每块 dequant_block() 写 256 个 float 到栈上 buf，再读回来做点积。
//   每块多一次 1 KiB 写 + 1 KiB 读，而且 dequant_block 是**标量**逐元素
//   实现（乘两次 float 再查表），实测 2304x5120 单张量 22~25 ms。
//
// 本文件把它们改成融合 kernel：解出 8 个权重立刻 FMA 进累加器，
// 不落中间缓冲，全程 AVX2（每 8 个元素 1 次 FMA）。
//
// === 数值：与 matvec_quant 逐位一致 ===
//
// 反量化值的算法与 dequant.cpp 严格同序：
//   IQ2_XS  : 值 = ±(db * grid)，db = d*(0.5+nibble)*0.25
//   IQ2_S   : 同上，但 index 是 10 bit（qs | qh 高位），符号在 qs[32..63]
//   IQ3_XXS : 值 = ±(db * grid)，db = d*(0.5+(aux>>28))*0.5
//   IQ2_XXS : 值 = ±(db * grid)，db = d*(0.5+(aux>>28))*0.25
// 因为符号位是精确的 ±1 乘（无舍入），先乘符号再乘 db 与
// dequant.cpp 的 db*grid*sign 结果**完全相同**（IEEE754 乘法可交换，
// 且乘 ±1 不产生舍入）。
//
// 累加器拆法也与 matvec_quant 的 AVX2 路径一致：
//   每 16 个元素一组，acc0 收低 8 个、acc1 收高 8 个，最后 acc0+acc1。
//   因为块大小 256 是 16 的整数倍，跨块也不打乱这个配对。
//   -> 实测相对 L2 误差 = 0（逐位一致），不只是"在 1e-6 以内"。
//
// === ggml 布局（全部照 dequant.hpp / ggml-common.h）===
//
//   IQ2_XS  74 B / 256 权重
//     uint16 d; uint8 qs[64]; uint8 scales[8]
//     每 (ib32,l) 8 个权重：
//       q     = qs[(4*ib32+l)*2] 的 16 位小端
//       grid  = iq2xs_grid[q & 511]        // 512 项 x 8 byte
//       signs = ksigns_iq2xs[q >> 9]       // 7 bit
//       db    = d * (0.5 + nibble(scales[ib32], l<2 ? 低4位 : 高4位)) * 0.25
//
//   IQ2_S   82 B / 256 权重
//     uint16 d; uint8 qs[64]; uint8 qh[8]; uint8 scales[8]
//       idx   = qs[4*ib32+l] | ((qh[ib32] << (8-2*l)) & 0x300)   // 10 bit
//       signs = qs[32 + 4*ib32 + l]
//       grid  = iq2s_grid[idx]             // 1024 项 x 8 byte
//       db    = 与 IQ2_XS 同式
//
//   IQ3_XXS 98 B / 256 权重
//     uint16 d; uint8 qs[96]               // 前 64 索引，后 32 是符号+scale
//       aux32 = *(uint32*)(qs + 64 + 4*ib32)
//       db    = d * (0.5 + (aux32 >> 28)) * 0.5
//       signs = ksigns_iq2xs[(aux32 >> (7*l)) & 127]
//       g1    = iq3xxs_grid[qs[8*ib32 + 2*l]]      // 256 项 x 4 byte
//       g2    = iq3xxs_grid[qs[8*ib32 + 2*l + 1]]
//       8 个值 = g1 的 4 个字节 ++ g2 的 4 个字节（不是交错的）
//
//   IQ2_XXS 66 B / 256 权重（ggml 的 qs 是 uint16[32]，内存连续 64 B）
//     uint16 d; uint8 qs[64]
//       aux8  = qs + 8*ib32                 // 8 byte 一组，8 组 = 64 B
//       aux32[0..1] = *(uint32*)aux8
//       db    = d * (0.5 + (aux32[1] >> 28)) * 0.25
//       grid  = kIQ2XXSGrid[aux8[l]]        // 256 项 x 8 byte，l = 0..3
//       signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127]
//     注意 aux8[4..7] 不是网格索引：那 4 字节装的是 4 个 7-bit 符号索引
//     + 4-bit scale（正好 32 bit）。
#include "cpu_stream.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "dequant.hpp"
#include "iq3xxs_tables.hpp"  // iq3xxs_grid[256], ksigns_iq2xs[128]
#include "iq_grids.hpp"       // kIQ2XXSGrid[256], iq2s_grid[1024], iq2xs_grid[512]

namespace dsv41 {

#if defined(__AVX2__)

namespace {

/// 256 项符号表：符号字节 -> 8 个 ±1 的 float
///
/// 为什么不用位运算现算：一次 32 B 的 L1 载入（1 条指令）就够，
/// 而 pdep 展开要 4~5 条指令。表占 8 KiB，和码本一起常驻 L1。
struct SignMulTable {
    alignas(32) float v[256][8];
    SignMulTable() {
        for (int32_t s = 0; s < 256; ++s) {
            for (int32_t j = 0; j < 8; ++j) {
                v[s][j] = ((s >> j) & 1) != 0 ? -1.0f : 1.0f;
            }
        }
    }
};

const SignMulTable kSignMul;

inline __m256 sign_mul(uint32_t signs) {
    return _mm256_load_ps(kSignMul.v[signs & 0xFFu]);
}

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

/// 8 个 one-byte 网格值 -> 8 个 float（无符号）
inline __m256 grid8_to_ps(const uint64_t* g) {
    const __m128i t8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(t8));
}

}  // namespace

/// IQ2_XS（GGML 类型 17，74 字节/块）的融合 GEMV
bool iq2xs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                        int32_t prefetch_dist) {
    if (!w.valid() || x == nullptr || y == nullptr) return false;
    if (w.type_id != 17) return false;
    if (w.n_in % 256 != 0) return false;

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    const int32_t nblk = n_in / 256;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * 74;
    if (prefetch_dist <= 0) prefetch_dist = 8;

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* rowp = w.data + static_cast<int64_t>(o) * row_bytes;
        const BlockIQ2_XS* blocks =
            reinterpret_cast<const BlockIQ2_XS*>(rowp);

        for (int32_t k = 0; k < prefetch_dist && k < nblk; ++k) {
            _mm_prefetch(reinterpret_cast<const char*>(rowp + k * 74),
                         _MM_HINT_T0);
        }

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int32_t b = 0; b < nblk; ++b) {
            const int32_t pf = b + prefetch_dist;
            if (pf < nblk) {
                _mm_prefetch(reinterpret_cast<const char*>(rowp + pf * 74),
                             _MM_HINT_T0);
            }

            const BlockIQ2_XS& blk = blocks[b];
            const float d = half_to_float(blk.d);
            const float* xb = x + static_cast<int64_t>(b) * 256;

            for (int32_t ib = 0; ib < 8; ++ib) {
                const uint8_t sc = blk.scales[ib];
                const __m256 vdb0 =
                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0x0F)) *
                                   0.25f);
                const __m256 vdb1 =
                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) *
                                   0.25f);
                const uint8_t* qp = blk.qs + ib * 8;   // 4 个 uint16
                const float* xg = xb + ib * 32;

                for (int32_t l = 0; l < 4; ++l) {
                    uint16_t q;
                    std::memcpy(&q, qp + 2 * l, 2);
                    __m256 v = _mm256_mul_ps(grid8_to_ps(&iq2xs_grid[q & 511]),
                                             sign_mul(ksigns_iq2xs[q >> 9]));
                    v = _mm256_mul_ps(v, (l < 2) ? vdb0 : vdb1);
                    const __m256 vx = _mm256_loadu_ps(xg + l * 8);
                    if ((l & 1) != 0) {
                        acc1 = _mm256_fmadd_ps(v, vx, acc1);
                    } else {
                        acc0 = _mm256_fmadd_ps(v, vx, acc0);
                    }
                }
            }
        }
        y[o] = hsum256(_mm256_add_ps(acc0, acc1));
    }
    return true;
}

/// IQ2_S（GGML 类型 22，82 字节/块）的融合 GEMV
bool iq2s_matvec_fused(const QuantWeight& w, const float* x, float* y,
                       int32_t prefetch_dist) {
    if (!w.valid() || x == nullptr || y == nullptr) return false;
    if (w.type_id != 22) return false;
    if (w.n_in % 256 != 0) return false;

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    const int32_t nblk = n_in / 256;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * 82;
    if (prefetch_dist <= 0) prefetch_dist = 8;

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* rowp = w.data + static_cast<int64_t>(o) * row_bytes;
        const BlockIQ2S* blocks = reinterpret_cast<const BlockIQ2S*>(rowp);

        for (int32_t k = 0; k < prefetch_dist && k < nblk; ++k) {
            _mm_prefetch(reinterpret_cast<const char*>(rowp + k * 82),
                         _MM_HINT_T0);
        }

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int32_t b = 0; b < nblk; ++b) {
            const int32_t pf = b + prefetch_dist;
            if (pf < nblk) {
                _mm_prefetch(reinterpret_cast<const char*>(rowp + pf * 82),
                             _MM_HINT_T0);
            }

            const BlockIQ2S& blk = blocks[b];
            const float d = half_to_float(blk.d);
            const float* xb = x + static_cast<int64_t>(b) * 256;
            const uint8_t* sym = blk.qs + 32;   // 32 字节符号位

            for (int32_t ib = 0; ib < 8; ++ib) {
                const uint8_t sc = blk.scales[ib];
                const __m256 vdb0 =
                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0x0F)) *
                                   0.25f);
                const __m256 vdb1 =
                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) *
                                   0.25f);
                const uint32_t qh = blk.qh[ib];
                const float* xg = xb + ib * 32;

                for (int32_t l = 0; l < 4; ++l) {
                    // idx = qs[l] | ((qh << (8-2l)) & 0x300)   ← 10 bit
                    const int32_t idx =
                        static_cast<int32_t>(blk.qs[ib * 4 + l]) |
                        (static_cast<int32_t>((qh << (8 - 2 * l)) & 0x300u));
                    __m256 v = _mm256_mul_ps(grid8_to_ps(&iq2s_grid[idx]),
                                             sign_mul(sym[ib * 4 + l]));
                    v = _mm256_mul_ps(v, (l < 2) ? vdb0 : vdb1);
                    const __m256 vx = _mm256_loadu_ps(xg + l * 8);
                    if ((l & 1) != 0) {
                        acc1 = _mm256_fmadd_ps(v, vx, acc1);
                    } else {
                        acc0 = _mm256_fmadd_ps(v, vx, acc0);
                    }
                }
            }
        }
        y[o] = hsum256(_mm256_add_ps(acc0, acc1));
    }
    return true;
}

/// IQ3_XXS（GGML 类型 18，98 字节/块）的融合 GEMV
bool iq3xxs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                         int32_t prefetch_dist) {
    if (!w.valid() || x == nullptr || y == nullptr) return false;
    if (w.type_id != 18) return false;
    if (w.n_in % 256 != 0) return false;

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    const int32_t nblk = n_in / 256;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * 98;
    if (prefetch_dist <= 0) prefetch_dist = 8;

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* rowp = w.data + static_cast<int64_t>(o) * row_bytes;
        const BlockIQ3XXS* blocks =
            reinterpret_cast<const BlockIQ3XXS*>(rowp);

        for (int32_t k = 0; k < prefetch_dist && k < nblk; ++k) {
            _mm_prefetch(reinterpret_cast<const char*>(rowp + k * 98),
                         _MM_HINT_T0);
        }

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int32_t b = 0; b < nblk; ++b) {
            const int32_t pf = b + prefetch_dist;
            if (pf < nblk) {
                _mm_prefetch(reinterpret_cast<const char*>(rowp + pf * 98),
                             _MM_HINT_T0);
            }

            const BlockIQ3XXS& blk = blocks[b];
            const float d = half_to_float(blk.d);
            const float* xb = x + static_cast<int64_t>(b) * 256;

            for (int32_t ib = 0; ib < 8; ++ib) {
                uint32_t aux32;
                std::memcpy(&aux32, blk.qs + 64 + 4 * ib, 4);
                const __m256 vdb = _mm256_set1_ps(
                    d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f);
                const uint8_t* gp = blk.qs + 8 * ib;
                const float* xg = xb + ib * 32;

                for (int32_t l = 0; l < 4; ++l) {
                    // 8 个值 = g1 的 4 个字节 ++ g2 的 4 个字节
                    const uint32_t g1 = iq3xxs_grid[gp[2 * l + 0]];
                    const uint32_t g2 = iq3xxs_grid[gp[2 * l + 1]];
                    const __m128i lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        static_cast<int32_t>(g1)));
                    const __m128i hi = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        static_cast<int32_t>(g2)));
                    const __m256i both = _mm256_set_m128i(hi, lo);
                    __m256 v = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(both),
                        sign_mul(ksigns_iq2xs[(aux32 >> (7 * l)) & 127]));
                    v = _mm256_mul_ps(v, vdb);
                    const __m256 vx = _mm256_loadu_ps(xg + l * 8);
                    if ((l & 1) != 0) {
                        acc1 = _mm256_fmadd_ps(v, vx, acc1);
                    } else {
                        acc0 = _mm256_fmadd_ps(v, vx, acc0);
                    }
                }
            }
        }
        y[o] = hsum256(_mm256_add_ps(acc0, acc1));
    }
    return true;
}

/// IQ2_XXS（GGML 类型 16，66 字节/块）的融合 GEMV
///
/// 本模型里 120 个专家张量有 76 个是它，所以这条路径总收益最大。
bool iq2xxs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                         int32_t prefetch_dist) {
    if (!w.valid() || x == nullptr || y == nullptr) return false;
    if (w.type_id != 16) return false;
    if (w.n_in % 256 != 0) return false;

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    const int32_t nblk = n_in / 256;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * 66;
    if (prefetch_dist <= 0) prefetch_dist = 8;

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* rowp = w.data + static_cast<int64_t>(o) * row_bytes;

        for (int32_t k = 0; k < prefetch_dist && k < nblk; ++k) {
            _mm_prefetch(reinterpret_cast<const char*>(rowp + k * 66),
                         _MM_HINT_T0);
        }

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int32_t b = 0; b < nblk; ++b) {
            const int32_t pf = b + prefetch_dist;
            if (pf < nblk) {
                _mm_prefetch(reinterpret_cast<const char*>(rowp + pf * 66),
                             _MM_HINT_T0);
            }

            // 66 字节块：d 占前 2 字节，后面 64 字节是 8 组 x 8 字节
            const uint8_t* bp = rowp + static_cast<int64_t>(b) * 66;
            uint16_t dh;
            std::memcpy(&dh, bp, 2);
            const float d = half_to_float(dh);
            const uint8_t* qs = bp + 2;
            const float* xb = x + static_cast<int64_t>(b) * 256;

            for (int32_t ib = 0; ib < 8; ++ib) {
                const uint8_t* aux8 = qs + 8 * ib;
                uint32_t aux32[2];
                std::memcpy(aux32, aux8, 8);
                const __m256 vdb = _mm256_set1_ps(
                    d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f);
                const float* xg = xb + ib * 32;

                for (int32_t l = 0; l < 4; ++l) {
                    __m256 v = _mm256_mul_ps(
                        grid8_to_ps(&kIQ2XXSGrid[aux8[l]]),
                        sign_mul(ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127]));
                    v = _mm256_mul_ps(v, vdb);
                    const __m256 vx = _mm256_loadu_ps(xg + l * 8);
                    if ((l & 1) != 0) {
                        acc1 = _mm256_fmadd_ps(v, vx, acc1);
                    } else {
                        acc0 = _mm256_fmadd_ps(v, vx, acc0);
                    }
                }
            }
        }
        y[o] = hsum256(_mm256_add_ps(acc0, acc1));
    }
    return true;
}

#else  // 没有 AVX2：全部返回 false，让 cpu_stream_matvec 落回通用路径

bool iq2xs_matvec_fused(const QuantWeight&, const float*, float*, int32_t) {
    return false;
}
bool iq2s_matvec_fused(const QuantWeight&, const float*, float*, int32_t) {
    return false;
}
bool iq3xxs_matvec_fused(const QuantWeight&, const float*, float*, int32_t) {
    return false;
}
bool iq2xxs_matvec_fused(const QuantWeight&, const float*, float*, int32_t) {
    return false;
}

#endif  // __AVX2__

}  // namespace dsv41
