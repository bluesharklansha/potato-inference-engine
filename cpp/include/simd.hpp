// ============================================================================
// simd.hpp -- 轻量 SIMD 辅助（AVX2 优先，自动回退）
//
// 为什么需要：
//   专家累加是逐元素标量循环：
//     for (i) y[i] += ww * down_out[i];
//   每层 6 个专家 + 1 个共享专家 = 7 次，每次 5120 维，
//   40 层合计 40 * 7 * 5120 = 143 万次标量乘加。
//   AVX2 一次处理 8 个 float，理论上限 8 倍。
//
// 本文件必须 ASCII、无 BOM。
// ============================================================================
#pragma once

#include <cstdint>

// MSVC 与 GCC/Clang 的 restrict 关键字不同
#if defined(_MSC_VER)
#define DSV41_RESTRICT __restrict
#else
#define DSV41_RESTRICT __restrict__
#endif

#if defined(__AVX2__)
#define DSV41_HAVE_AVX2 1
#include <immintrin.h>
#endif

namespace dsv41 {

/// y[i] += scale * x[i]  (n 个 float)
inline void axpy_f32(float* DSV41_RESTRICT y, const float* DSV41_RESTRICT x,
                     float scale, int32_t n) {
    int32_t i = 0;
#ifdef DSV41_HAVE_AVX2
    const __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vy = _mm256_loadu_ps(y + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vscale, vx, vy));
    }
#endif
    for (; i < n; ++i) y[i] += scale * x[i];
}

/// y[i] += x[i]
inline void add_f32(float* DSV41_RESTRICT y, const float* DSV41_RESTRICT x,
                    int32_t n) {
    int32_t i = 0;
#ifdef DSV41_HAVE_AVX2
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vy = _mm256_loadu_ps(y + i);
        _mm256_storeu_ps(y + i, _mm256_add_ps(vy, vx));
    }
#endif
    for (; i < n; ++i) y[i] += x[i];
}

/// 是否有 AVX2 编译开关
inline bool have_avx2() noexcept {
#ifdef DSV41_HAVE_AVX2
    return true;
#else
    return false;
#endif
}

}  // namespace dsv41
