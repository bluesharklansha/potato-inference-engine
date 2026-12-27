// probe_ops_actq.cpp -- act_quant（E4M3 量化-反量化）AVX2 融合向量化探针
//
// 参考 = 当前 dsv41::act_quant_dequant_inplace（标量位运算版，已与旧 pow 版逐位
// 对拍过）。候选 = 本文件里的向量化实现（同一算术语义）。同进程逐位对拍 + 计时。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "act_quant.hpp"
#include "fp8.hpp"
#include "simd.hpp"
#if defined(__AVX2__) || defined(DSV41_HAVE_AVX2)
#include <immintrin.h>
#endif

namespace {

float ref_dq(float q) {
    // 标量参考：f32_to_e4m3 后再 e4m3_to_f32
    return dsv41::e4m3_to_f32(dsv41::f32_to_e4m3(q));
}

#if defined(__AVX2__)
/// 8 个 q（已 clamp 到 [-448,448]、有限）-> decode(encode(q))，逐位等价。
inline __m256 e4m3_qdq_vec(__m256 q) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i qi = _mm256_castps_si256(q);
    __m256i sgn = _mm256_and_si256(qi, sign_mask);
    __m256 a = _mm256_and_ps(q, _mm256_castsi256_ps(abs_mask));
    __m256i ai = _mm256_castps_si256(a);

    // ---- 小值区：m = round_half_away(a*512)，m<=7；结果 m * 2^-9 ----
    __m256 x = _mm256_mul_ps(a, _mm256_set1_ps(512.0f));
    __m256i fl = _mm256_cvttps_epi32(x);            // 正数，截断 = floor
    __m256 frac = _mm256_sub_ps(x, _mm256_cvtepi32_ps(fl));
    __m256i inc = _mm256_castps_si256(
        _mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ));
    __m256i m = _mm256_add_epi32(fl, _mm256_and_si256(inc, _mm256_set1_epi32(1)));
    m = _mm256_min_epi32(m, _mm256_set1_epi32(7));
    __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(m), _mm256_set1_ps(1.0f / 512.0f));

    // ---- 正规区：3-bit 尾数 half-away 舍入 + 进位；重建 float ----
    __m256i E = _mm256_and_si256(_mm256_srli_epi32(ai, 23), _mm256_set1_epi32(0xFF));
    __m256i mb = _mm256_and_si256(ai, _mm256_set1_epi32(0x7FFFFF));
    __m256i mant = _mm256_srli_epi32(
        _mm256_add_epi32(mb, _mm256_set1_epi32(0x80000)), 20);
    __m256i ov = _mm256_cmpgt_epi32(mant, _mm256_set1_epi32(7));
    mant = _mm256_andnot_si256(ov, mant);
    E = _mm256_add_epi32(E, _mm256_and_si256(ov, _mm256_set1_epi32(1)));
    __m256i nbits = _mm256_or_si256(_mm256_slli_epi32(E, 23),
                                    _mm256_slli_epi32(mant, 20));
    __m256 norm = _mm256_castsi256_ps(nbits);

    // a < 2^-6 (0x3C800000) -> 小值区
    __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        _mm256_set1_epi32(0x3C800000), ai));
    __m256 mag = _mm256_blendv_ps(norm, sub, is_sub);
    __m256 r = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_castps_si256(mag), sgn));
    return r;
}

inline __m256 clamp448(__m256 q) {
    q = _mm256_max_ps(q, _mm256_set1_ps(-448.0f));
    q = _mm256_min_ps(q, _mm256_set1_ps(448.0f));
    return q;
}

void scalar_block(float* p, int32_t block) {
    constexpr float kFp8Max = 448.0f;
    float amax = 0.0f;
    for (int32_t i = 0; i < block; ++i) {
        const float v = std::fabs(p[i]);
        if (v > amax) amax = v;
    }
    if (amax < 1e-4f) amax = 1e-4f;
    float s = amax * (1.0f / kFp8Max);
    s = std::exp2(std::ceil(std::log2(s)));
    const float inv_s = 1.0f / s;
    for (int32_t i = 0; i < block; ++i) {
        float q = p[i] * inv_s;
        if (q > kFp8Max) q = kFp8Max;
        if (q < -kFp8Max) q = -kFp8Max;
        p[i] = ref_dq(q) * s;
    }
}

void vec_act_quant(float* x, int32_t n, int32_t block) {
    if (block % 8 != 0) {
        // 不支持的 block 走标量（本探针只测 32）
        for (int32_t b = 0; b + block <= n; b += block) scalar_block(x + b, block);
        return;
    }
    for (int32_t base = 0; base + block <= n; base += block) {
        float* p = x + base;
        __m256 m = _mm256_setzero_ps();
        bool any_nan = false;
        for (int32_t i = 0; i < block; i += 8) {
            const __m256 v = _mm256_loadu_ps(p + i);
            any_nan |= _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0;
            m = _mm256_max_ps(m, _mm256_andnot_ps(
                _mm256_set1_ps(-0.0f), v));
        }
        if (any_nan) {  // NaN 语义按标量（极少）
            scalar_block(p, block);
            continue;
        }
        // 水平 max
        __m128 lo = _mm256_castps256_ps128(m);
        __m128 hi = _mm256_extractf128_ps(m, 1);
        __m128 s4 = _mm_max_ps(lo, hi);
        s4 = _mm_max_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_max_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        float amax = _mm_cvtss_f32(s4);
        if (amax < 1e-4f) amax = 1e-4f;
        float s = amax * (1.0f / 448.0f);
        s = std::exp2(std::ceil(std::log2(s)));
        const float inv_s = 1.0f / s;
        const __m256 vinv = _mm256_set1_ps(inv_s);
        const __m256 vs = _mm256_set1_ps(s);
        for (int32_t i = 0; i < block; i += 8) {
            __m256 q = _mm256_mul_ps(_mm256_loadu_ps(p + i), vinv);
            q = clamp448(q);
            _mm256_storeu_ps(p + i, _mm256_mul_ps(e4m3_qdq_vec(q), vs));
        }
    }
}
#endif

void ref_actq(float* x, int32_t n, int32_t block, bool round_scale) {
    for (int32_t base = 0; base + block <= n; base += block) {
        scalar_block(x + base, block);
        (void)round_scale;
    }
}

uint64_t g_rng = 0x123456789abcdefull;
uint32_t rnd32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 32);
}
float rndf() { return static_cast<float>(rnd32() >> 8) / 16777216.0f; }

int cmp_bits(const std::vector<float>& a, const std::vector<float>& b) {
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (bad < 5)
                std::printf("  mismatch i=%zu a=%.9g(0x%08x) b=%.9g(0x%08x)\n",
                            i, a[i], ua, b[i], ub);
            ++bad;
        }
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc)
            reps = std::atoi(argv[++i]);
    }

    // ---- 1. 逐位对拍：多种分布 x 多 block ----
    std::vector<float> xs;
    xs.push_back(0.0f);
    xs.push_back(-0.0f);
    // 深度测试小值/边界：q 落在 E4M3 每个网格点附近
    for (int k = 0; k < 8; ++k) {
        const float base = (k + 0.5f) / 512.0f;  // subnormal 舍入边界（乘 512 后 x.5）
        float v = base;
        for (int j = 0; j < 6; ++j) {
            xs.push_back(v);
            float n = std::nextafterf(v, 0.0f);
            xs.push_back(n);
            v = std::nextafterf(v, 1.0f);
            if (j >= 3) break;
        }
    }
    // 正规区 3-bit 尾数舍入边界（1.0625 / 1.1875 ...）
    for (float e = 1.0f; e <= 256.0f; e *= 2.0f) {
        for (int m = 0; m < 8; ++m) {
            const float v = e * (1.0f + (m + 0.5f) / 8.0f);
            xs.push_back(v);
            xs.push_back(std::nextafterf(v, 0.0f));
        }
    }
    for (float v : {448.0f, -448.0f, 0.015625f, 0.0156249f, 0.0156251f,
                    0.0009765625f, 0.001953125f * 6.5f, 7.0f / 512.0f,
                    464.0f, -464.0f}) {
        xs.push_back(v);
    }
    // 用这些值填充成很多 32 块（随机每块一个缩放/混合）
    {
        std::vector<float> a, b;
        const size_t total = (1u << 20);  // 1M
        a.resize(total);
        for (size_t i = 0; i < total; ++i) {
            if ((i & 1023) < xs.size()) {
                a[i] = xs[(i & 1023)];
            } else {
                const float u = rndf();
                const int e = -12 + static_cast<int>(rnd32() % 22);
                const float mag = std::ldexp(0.5f + u, e);
                a[i] = (rnd32() & 1) ? -mag : mag;
            }
        }
        b = a;
        ref_actq(b.data(), static_cast<int32_t>(total), 32, true);
        dsv41::act_quant_dequant_inplace(
            a.data(), static_cast<int32_t>(total), 32, true);
        const int bad = cmp_bits(a, b);
        std::printf("1M log-uniform + 边界: bad=%d %s\n", bad,
                    bad == 0 ? "BIT-EXACT" : "MISMATCH");
        if (bad) return 1;
    }

    // ---- 2. 计时：32768 元素（wo_a 每层输出）----
    const int32_t n = 32768;
    std::vector<float> x0(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i)
        x0[static_cast<size_t>(i)] =
            (static_cast<float>(rnd32() >> 8) / 16777216.0f - 0.5f) * 4.0f;
    std::vector<float> xr = x0, xv = x0;
    ref_actq(xr.data(), n, 32, true);
    dsv41::act_quant_dequant_inplace(xv.data(), n, 32, true);
    const int bad = cmp_bits(xr, xv);
    using Clock = std::chrono::steady_clock;
    std::vector<double> tr, tv;
    for (int r = 0; r < reps; ++r) {
        xr = x0;
        auto t0 = Clock::now();
        ref_actq(xr.data(), n, 32, true);
        tr.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        xv = x0;
        t0 = Clock::now();
        dsv41::act_quant_dequant_inplace(xv.data(), n, 32, true);
        tv.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    std::sort(tr.begin(), tr.end());
    std::sort(tv.begin(), tv.end());
    std::printf("act_quant(32768) bad=%d  scalar_us=%.1f  vec_us=%.1f  ratio=%.2fx\n",
                bad, tr[tr.size() / 2], tv[tv.size() / 2],
                tr[tr.size() / 2] / (tv[tv.size() / 2] + 1e-9));
    return bad ? 1 : 0;
}
