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

#pragma once

#include <cmath>
#include <cstdint>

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

    for (int32_t base = 0; base + block <= n; base += block) {
        float* p = x + base;

        float amax = 0.0f;
        for (int32_t i = 0; i < block; ++i) {
            const float v = std::fabs(p[i]);
            if (v > amax) amax = v;
        }
        if (amax < kAmin) amax = kAmin;

        // scale 的分支（kernel.py:160-166）
        const float s_raw = amax / kFp4Max;
        float s;
        if (e8m0_scale) {
            // e8m0 = 2 的幂，向上取整（fast_round_scale）
            s = std::exp2(std::ceil(std::log2(s_raw)));
        } else {
            // e4m3：scale 本身也量化到 e4m3
            s = e4m3_to_f32(f32_to_e4m3(s_raw));
        }
        if (s == 0.0f) continue;
        const float inv_s = 1.0f / s;

        for (int32_t i = 0; i < block; ++i) {
            float q = p[i] * inv_s;
            if (q > kFp4Max) q = kFp4Max;
            if (q < -kFp4Max) q = -kFp4Max;
            // 量化到 e2m1 再反量化：模拟官方 inplace 路径
            p[i] = detail::quant_e2m1(q) * s;
        }
    }
}

}  // namespace dsv41
