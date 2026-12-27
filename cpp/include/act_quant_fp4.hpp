// act_quant_fp4.hpp -- 官方的 block-wise FP4 (e2m1) 量化-反量化
//
// 严格对应官方 kernel.py:128-181 的 fp4_quant_kernel。
//
// 官方调用点：model.py:761
//   fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
// 即压缩 KV latent 用 fp4 量化，block 16，scale 用 e4m3 存储。
//
// 算法（kernel.py:158-172）：
//   fp4_max = 6.0
//   amax = max(|x|) over block
//   amax = max(amax, 6 * 2^-9)        // scale_dtype==FP8 时的下界
//   s    = e4m3(amax / 6.0)           // scale 本身量化为 e4m3
//   y    = e2m1(clamp(x / s, -6, 6))
//   inplace: y = dequant_e2m1(y) * s
//
// e2m1 的 16 个取值：{0, .5, 1, 1.5, 2, 3, 4, 6} 及其负数。
// 项目已有 kvalues_fp4[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
// 即上述值 × 2，使用时除以 2。
//
// AVX2 路径：block%8==0 且块内全有限时 8 路一次算完 amax / clamp / e2m1
// 舍入 / 乘 s。e2m1 的「最近可表示值，平局取较小绝对值」（标量 quant_e2m1
// 用严格 < 的循环）等价于按中点 0.25/0.75/1.25/1.75/2.5/3.5/5.0 严格大于
// 才升级；全部逐位一致（探针 ops_probe_fp4：1M + 边界 bad=0）。

#pragma once

#include <cmath>
#include <cstdint>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "fp8.hpp"

namespace dsv41 {

namespace detail {

/// e2m1 的 16 个取值（已乘 2，与 kvalues_fp4 一致）
inline constexpr int8_t kE2M1x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12};

/// 把一个值量化到最近的 e2m1（返回实际值，不是索引）
///
/// 官方用 FP4 类型转换（T.Cast(FP4, ...)），语义是「四舍五入到最近可表示值」。
inline float quant_e2m1(float v) {
    // 候选值的绝对值（未乘 2）：0, .5, 1, 1.5, 2, 3, 4, 6
    static constexpr float kAbs[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(v);
    float best = kAbs[0];
    float bestd = std::fabs(a - kAbs[0]);
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(a - kAbs[i]);
        if (d < bestd) {
            bestd = d;
            best = kAbs[i];
        }
    }
    return (v < 0.0f) ? -best : best;
}

inline void fp4_scalar_block(float* p, int32_t block, bool e8m0_scale) {
    constexpr float kFp4Max = 6.0f;
    constexpr float kAminE4M3 = 6.0f * (1.0f / 512.0f);
    const float kAmin = e8m0_scale ? 6.0f * std::ldexp(1.0f, -126)
                                   : kAminE4M3;
    float amax = 0.0f;
    for (int32_t i = 0; i < block; ++i) {
        const float v = std::fabs(p[i]);
        if (v > amax) amax = v;
    }
    if (amax < kAmin) amax = kAmin;
    const float s_raw = amax / kFp4Max;
    float s;
    if (e8m0_scale) {
        s = std::exp2(std::ceil(std::log2(s_raw)));
    } else {
        s = e4m3_to_f32(f32_to_e4m3(s_raw));
    }
    if (s == 0.0f) return;
    const float inv_s = 1.0f / s;
    for (int32_t i = 0; i < block; ++i) {
        float q = p[i] * inv_s;
        if (q > kFp4Max) q = kFp4Max;
        if (q < -kFp4Max) q = -kFp4Max;
        p[i] = quant_e2m1(q) * s;
    }
}

#ifdef __AVX2__

inline float hmax_ps_fp4(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

/// 8 个已 clamp 到 [-6,6]、有限的 q -> quant_e2m1(q)（逐位等价标量）。
inline __m256 e2m1_qdq_vec(__m256 q) {
    const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), q);
    __m256 v = _mm256_setzero_ps();
    // 中点严格大于才升级（平局取较小绝对值，与标量严格 < 循环一致）
    v = _mm256_blendv_ps(v, _mm256_set1_ps(0.5f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(0.25f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(1.0f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(0.75f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(1.5f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(1.25f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(2.0f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(1.75f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(3.0f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(2.5f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(4.0f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(3.5f), _CMP_GT_OQ));
    v = _mm256_blendv_ps(v, _mm256_set1_ps(6.0f),
                         _mm256_cmp_ps(a, _mm256_set1_ps(5.0f), _CMP_GT_OQ));
    // 标量：(v < 0) ? -best : best；q=-0 走 else（+0），q<0 且舍入为 0 得 -0
    const __m256 neg = _mm256_cmp_ps(q, _mm256_setzero_ps(), _CMP_LT_OQ);
    const __m256 nv = _mm256_xor_ps(v, _mm256_set1_ps(-0.0f));
    return _mm256_blendv_ps(v, nv, neg);
}

#endif  // __AVX2__

}  // namespace detail

/// 把 x[i] 按 block 量化到 e2m1 再反量化，原地写回。
///
/// n 必须能被 block 整除。
inline void fp4_quant_dequant_inplace(float* x, int32_t n, int32_t block,
                                      bool e8m0_scale = false) {
    if (x == nullptr || n <= 0 || block <= 0) return;
    constexpr float kFp4Max = 6.0f;
    // kernel.py:162 / 165 —— 两种 scale 格式的下界不同
    //   e4m3 scale（压缩 latent）: amax = max(amax, 6 * 2^-9)
    //   e8m0 scale（indexer）    : amax = max(amax, 6 * 2^-126)
    constexpr float kAminE4M3 = 6.0f * (1.0f / 512.0f);
    const float kAmin = e8m0_scale
                            ? 6.0f * std::ldexp(1.0f, -126)
                            : kAminE4M3;

#ifdef __AVX2__
    if ((block & 7) == 0) {
        const __m256 vinf = _mm256_set1_ps(INFINITY);
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (int32_t base = 0; base + block <= n; base += block) {
            float* p = x + base;
            __m256 vmax = _mm256_setzero_ps();
            int bad = 0;
            for (int32_t i = 0; i < block; i += 8) {
                const __m256 v = _mm256_loadu_ps(p + i);
                const __m256 av = _mm256_and_ps(v, vabs);
                vmax = _mm256_max_ps(vmax, av);
                bad |= _mm256_movemask_ps(
                    _mm256_cmp_ps(av, vinf, _CMP_NLT_UQ));
            }
            if (bad != 0) {
                detail::fp4_scalar_block(p, block, e8m0_scale);
                continue;
            }
            float amax = detail::hmax_ps_fp4(vmax);
            if (amax < kAmin) amax = kAmin;
            const float s_raw = amax / kFp4Max;
            float s;
            if (e8m0_scale) {
                s = std::exp2(std::ceil(std::log2(s_raw)));
            } else {
                s = e4m3_to_f32(f32_to_e4m3(s_raw));
            }
            if (s == 0.0f) continue;
            const float inv_s = 1.0f / s;
            const __m256 vinv = _mm256_set1_ps(inv_s);
            const __m256 vs = _mm256_set1_ps(s);
            const __m256 vhi = _mm256_set1_ps(kFp4Max);
            const __m256 vlo = _mm256_set1_ps(-kFp4Max);
            for (int32_t i = 0; i < block; i += 8) {
                __m256 q = _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv);
                q = _mm256_max_ps(q, vlo);
                q = _mm256_min_ps(q, vhi);
                const __m256 dq = detail::e2m1_qdq_vec(q);
                _mm256_storeu_ps(p + i, _mm256_mul_ps(dq, vs));
            }
        }
        return;
    }
#endif

    for (int32_t base = 0; base + block <= n; base += block) {
        detail::fp4_scalar_block(x + base, block, e8m0_scale);
    }
}

}  // namespace dsv41
