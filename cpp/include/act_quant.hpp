// act_quant.hpp -- 官方的 block-wise FP8 量化-反量化（模拟量化）
//
// 严格对应官方 kernel.py:41-95 的 act_quant_kernel + kernel.py:98-124 的 act_quant。
//
// 为什么需要：官方在 model.py 里对三处做了 act_quant(..., inplace=True)：
//   708: avt_quant(kv, fp8_block_size, scale_fmt, scale_dtype, True)   滑窗 KV
//   761: fp4_act_quant(latent, 16, True, ...)                          压缩 latent
//   787: act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)    attention 输出
//
// inplace=True 的语义是「量化再反量化」：把张量过一遍 e4m3 的舍入噪声，
// 再写回原位。这不是压缩存储，而是训练时就存在的模拟量化（QAT）。
// 缺了这一步，数值与官方有系统性偏差。
//
// 算法（kernel.py:74-93）：
//   amax = max(|x|) over the block
//   amax = max(amax, 1e-4)
//   s    = amax / 448                                    （round_scale 时取 2 的幂）
//   y    = e4m3(clamp(x / s, -448, 448)) * s             （inplace 路径）
//
// block_size：官方默认 128，但调用点传的是 fp8_block_size；
// 压缩 latent 用 16。本实现支持任意能被 n 整除的 block_size。
//
// AVX2 路径：对 block%（8）==0 且块内全有限的块，8 路一次算完
// amax / clamp / E4M3 舍入-解码 / 乘 s；与标量逐位一致（探针
// ops_probe_actq：1M log-uniform + 边界 bad=0）。含 NaN/inf 的块、
// 或 block 不是 8 的倍数时回退标量，语义不变。

#pragma once

#include <cmath>
#include <cstdint>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "fp8.hpp"

namespace dsv41 {
namespace actq_detail {

/// 单块标量实现（也是非 AVX2 / NaN / 非 8 倍数 block 的回退）。
inline void scalar_block(float* p, int32_t block, bool round_scale) {
    constexpr float kFp8Max = 448.0f;
    constexpr float kInv = 1.0f / kFp8Max;

    float amax = 0.0f;
    for (int32_t i = 0; i < block; ++i) {
        const float v = std::fabs(p[i]);
        if (v > amax) amax = v;
    }
    if (amax < 1e-4f) amax = 1e-4f;

    float s = amax * kInv;
    if (round_scale) {
        s = std::exp2(std::ceil(std::log2(s)));
    }
    const float inv_s = 1.0f / s;

    for (int32_t i = 0; i < block; ++i) {
        float q = p[i] * inv_s;
        if (q > kFp8Max) q = kFp8Max;
        if (q < -kFp8Max) q = -kFp8Max;
        const float dq = e4m3_to_f32(f32_to_e4m3(q));
        p[i] = dq * s;
    }
}

#ifdef __AVX2__

/// 8 个 q（已 clamp 到 [-448,448]、有限）-> e4m3 舍入再解码（逐位等价标量）。
inline __m256 e4m3_qdq_vec(__m256 q) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i ai = _mm256_and_si256(_mm256_castps_si256(q), abs_mask);
    const __m256i sgn = _mm256_and_si256(_mm256_castps_si256(q), sign_mask);
    const __m256 a = _mm256_castsi256_ps(ai);

    // 小值区：m = round_half_away(a*512)（clamp 7）；结果 m * 2^-9。
    // 不用 x+0.5 后截断：x 跨 1.0 二进制位时 +0.5 会二次舍入（如 x=1.5-2^-23
    // 会被舍成 2.0），改成 floor + (frac>=0.5) 精确等价 lround。
    const __m256 x = _mm256_mul_ps(a, _mm256_set1_ps(512.0f));
    const __m256i fl = _mm256_cvttps_epi32(x);
    const __m256 frac = _mm256_sub_ps(x, _mm256_cvtepi32_ps(fl));
    const __m256i inc = _mm256_castps_si256(
        _mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ));
    __m256i m = _mm256_add_epi32(fl, _mm256_and_si256(inc, _mm256_set1_epi32(1)));
    m = _mm256_min_epi32(m, _mm256_set1_epi32(7));
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(m),
                                     _mm256_set1_ps(1.0f / 512.0f));

    // 正规区：3-bit 尾数 half-away 舍入 (mb + 2^19) >> 20，进位 +1 到指数；
    // 解码 = 拼回 float 指数/尾数（exp_e4m3 + 120）。
    const __m256i E = _mm256_and_si256(_mm256_srli_epi32(ai, 23),
                                       _mm256_set1_epi32(0xFF));
    const __m256i mb = _mm256_and_si256(ai, _mm256_set1_epi32(0x7FFFFF));
    __m256i mant = _mm256_srli_epi32(
        _mm256_add_epi32(mb, _mm256_set1_epi32(0x80000)), 20);
    const __m256i ov = _mm256_cmpgt_epi32(mant, _mm256_set1_epi32(7));
    mant = _mm256_andnot_si256(ov, mant);
    const __m256i E2 = _mm256_add_epi32(
        E, _mm256_and_si256(ov, _mm256_set1_epi32(1)));
    const __m256 norm = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_slli_epi32(E2, 23), _mm256_slli_epi32(mant, 20)));

    // a < 2^-6（0x3C800000）走小值区
    const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        _mm256_set1_epi32(0x3C800000), ai));
    const __m256 mag = _mm256_blendv_ps(norm, sub, is_sub);
    return _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_castps_si256(mag), sgn));
}

inline float hmax_ps(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

#endif  // __AVX2__

}  // namespace actq_detail

/// 把 x[i] 按 block 量化到 e4m3 再反量化，原地写回。
///
/// n 必须能被 block 整除。
/// round_scale=true 时 scale 取 2 的幂（对应 scale_fmt 非空的 MXFP 路径）。
inline void act_quant_dequant_inplace(float* x, int32_t n, int32_t block,
                                      bool round_scale = false) {
    if (x == nullptr || n <= 0 || block <= 0) return;
    constexpr float kFp8Max = 448.0f;
    constexpr float kInv = 1.0f / kFp8Max;

#ifdef __AVX2__
    if ((block & 7) == 0) {
        const __m256 vinf = _mm256_set1_ps(INFINITY);
        const __m256 vabs_mask = _mm256_castsi256_ps(
            _mm256_set1_epi32(0x7FFFFFFF));
        for (int32_t base = 0; base + block <= n; base += block) {
            float* p = x + base;

            // amax = max(|x|) ＋ 是否含非有限（NaN/inf）
            __m256 vmax = _mm256_setzero_ps();
            int bad = 0;
            for (int32_t i = 0; i < block; i += 8) {
                const __m256 v = _mm256_loadu_ps(p + i);
                const __m256 av = _mm256_and_ps(v, vabs_mask);
                vmax = _mm256_max_ps(vmax, av);
                bad |= _mm256_movemask_ps(
                    _mm256_cmp_ps(av, vinf, _CMP_NLT_UQ));
            }
            if (bad != 0) {
                actq_detail::scalar_block(p, block, round_scale);
                continue;
            }
            float amax = actq_detail::hmax_ps(vmax);
            if (amax < 1e-4f) amax = 1e-4f;

            float s = amax * kInv;
            if (round_scale) {
                // 与原标量路径同一个 libm 调用，逐位一致
                s = std::exp2(std::ceil(std::log2(s)));
            }
            const float inv_s = 1.0f / s;
            const __m256 vinv = _mm256_set1_ps(inv_s);
            const __m256 vs = _mm256_set1_ps(s);
            const __m256 vmaxf = _mm256_set1_ps(kFp8Max);
            const __m256 vminf = _mm256_set1_ps(-kFp8Max);
            for (int32_t i = 0; i < block; i += 8) {
                __m256 q = _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv);
                // 与标量 `if (q > 448) ...; if (q < -448) ...;` 等价
                // （max_ps(q,-448) 再 min_ps(.,448)；有限值下号位不变）
                q = _mm256_max_ps(q, vminf);
                q = _mm256_min_ps(q, vmaxf);
                const __m256 dq = actq_detail::e4m3_qdq_vec(q);
                _mm256_storeu_ps(p + i, _mm256_mul_ps(dq, vs));
            }
        }
        return;
    }
#endif

    for (int32_t base = 0; base + block <= n; base += block) {
        actq_detail::scalar_block(x + base, block, round_scale);
    }
}

}  // namespace dsv41
