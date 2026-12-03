// cpu_stream_iq1s.cpp -- IQ1_S 专用的融合 GEMV
//
// IQ1_S 占 UD-IQ1-S 模型的绝大部分专家权重（每层 3 个 884 MB 的张量），
// 所以单独优化它有最大收益。
//
// === 为什么融合 ===
//
// 现有路径：dequant_iq1_s 写 256 个 float 到 buf，再读回来做点积。
//   每块多一次 1 KiB 写 + 1 KiB 读。
//   2304 行 x 20 块 = 46080 块 -> 92 MiB 冗余流量。
//
// 融合后：解一个元素就立刻乘累加，不落内存。
//
// === IQ1_S 格式（50 字节/256 元素，严格按 ggml block_iq1_s）===
//
//   uint16_t d;          // fp16 全局 scale
//   uint8_t  qs[32];     // grid 索引的低 8 位
//   uint16_t scales[8];  // 本引擎的字段名，对应 ggml 的 qh[8]
//
//   元素 i 的值 = dl * (kIQ1SGrid[idx][j] + delta)
//     ib = i >> 5 (0..7), l = (i & 31) >> 3 (0..3), j = i & 7
//     dl    = d * (2 * ((scales[ib] >> 12) & 7) + 1)      ← bits 12..14
//     delta = (scales[ib] & 0x8000) ? -0.125 : +0.125      ← bit 15
//     idx   = qs[ib*4 + l] | (((scales[ib] >> 3*l) & 7) << 8)   ← 11 bit
//
//   注意 grid 值本身已带 ±1，**没有**单独的符号位字段；
//   scales 也不是「4 bit 索引 + 8 bit 整数 delta」，那是旧实现的误读。
//
// === 向量化思路 ===
//
// 一个 (ib, l) 子组 = 8 个连续元素，共用一个 idx / dl / delta：
//   - 取 8 个 int8 网格值，转 int32 再转 float
//   - 先加 delta 再乘 dl（与 dequant.cpp / cuda/iq1s.cu 同序）
//   - AVX2 FMA 与 x 乘累加
//
// 256 元素 = 8 组 x 4 子组 = 32 次 8 宽 FMA。
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "dequant.hpp"
#include "iq1s_grid_table.hpp"
#include "linear.hpp"

// 网格直接用 iq1s_grid_table.hpp 的 kIQ1SGrid2048[2048][8]（第 40 行已 include）。
//
// 原来这里有一份 kTernaryGridLocal[16][8] 的副本，是错的：
//   1. 只有 16 种模式（真实 2048 种）
//   2. lane 4-7 恒为 0（真实网格 8 个 lane 都用）
//   3. 没有 -1（真实网格每 lane 约 1200 次用到 -1）
// 而且整段 AVX2 逻辑都基于错误语义（4 bit 索引 + 整数 delta + 单独的符号位）。

namespace {

inline float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? std::nanf("") : INFINITY;
    } else {
        const uint32_t b = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &b, 4);
    }
    return sign ? -v : v;
}

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

}  // namespace

namespace dsv41 {

/// IQ1_S 融合 GEMV（单行，带预取）
///
/// 返回 false 表示类型不匹配或参数错误。
bool iq1s_matvec_fused(const QuantWeight& w, const float* x, float* y,
                       int32_t prefetch_blocks) {
    using dsv41::BlockIQ1S;
    if (!w.valid() || x == nullptr || y == nullptr) return false;
    if (w.type_id != 19) return false;

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    if (n_in % 256 != 0) return false;
    const int32_t nblk = n_in / 256;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * 50;

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* rowp = w.data + static_cast<int64_t>(o) * row_bytes;
        const BlockIQ1S* blocks = reinterpret_cast<const BlockIQ1S*>(rowp);

        // 预取起始几个块
        for (int32_t k = 0; k < prefetch_blocks && k < nblk; ++k) {
            _mm_prefetch(reinterpret_cast<const char*>(rowp + k * 50), _MM_HINT_T0);
        }

        __m256 acc = _mm256_setzero_ps();

        for (int32_t b = 0; b < nblk; ++b) {
            const int32_t pf = b + prefetch_blocks;
            if (pf < nblk) {
                _mm_prefetch(reinterpret_cast<const char*>(rowp + pf * 50),
                             _MM_HINT_T0);
            }

            const BlockIQ1S& blk = blocks[b];
            const float d = h2f(blk.d);
            const float* xb = x + static_cast<int64_t>(b) * 256;

            // 8 个组（ib），每组 32 个元素 = 4 个子组（l），每个子组 8 元素（j）
            //
            // 按 ggml 的 dequantize_row_iq1_s：
            //   idx   = qs[ib*4 + l] | (((qh[ib] >> 3*l) & 7) << 8)   // 11 bit
            //   dl    = d * (2*((qh[ib] >> 12) & 7) + 1)
            //   delta = (qh[ib] & 0x8000) ? -0.125 : +0.125
            //   value = dl * (grid[idx][j] + delta)
            //
            // grid 值本身已带 ±1，不再需要额外的符号位展开。
            for (int32_t g = 0; g < 8; ++g) {
                const uint16_t qh = blk.scales[g];
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
                const __m256 vdl = _mm256_set1_ps(dl);
                // delta 是 ±0.125 的**浮点**偏移（不是整数），符号在 bit15。
                // 必须与 dequant.cpp 同序：先 (grid + delta)，再乘 dl。
                // 若改写成 dl*grid + dl*delta，会有 1 ulp 级差异，
                // 三处实现就不再逐位一致了。
                const __m256 vdelta =
                    _mm256_set1_ps((qh & 0x8000u) ? -0.125f : 0.125f);

                for (int32_t sub = 0; sub < 4; ++sub) {
                    const int32_t i = g * 32 + sub * 8;
                    const int32_t idx =
                        static_cast<int32_t>(blk.qs[g * 4 + sub]) |
                        (static_cast<int32_t>((qh >> (3 * sub)) & 7u) << 8);

                    // 8 个 int8 网格值 -> 8 个 float
                    const __m128i t8 = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(kIQ1SGrid2048[idx]));
                    const __m256i t32 = _mm256_cvtepi8_epi32(t8);
                    const __m256 vf = _mm256_cvtepi32_ps(t32);

                    // v = dl * (grid + delta)
                    const __m256 v =
                        _mm256_mul_ps(_mm256_add_ps(vf, vdelta), vdl);
                    const __m256 vx = _mm256_loadu_ps(xb + i);
                    acc = _mm256_fmadd_ps(v, vx, acc);
                }
            }
        }
        y[o] = hsum256(acc);
    }
    return true;
}

}  // namespace dsv41
