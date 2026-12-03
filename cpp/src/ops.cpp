// ============================================================================
// ops.cpp
// ============================================================================
#include "simd.hpp"

#if defined(DSV41_HAVE_AVX2)
#include <immintrin.h>
#endif
#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace dsv41 {

namespace {

/// fp16 编码与解码（CPU 侧，仅用于 scale）
uint16_t f2h(float f) {
    // float -> half，含 denormal 与舍入。
    //
    // 原实现：
    //   if (exp <= 0) return sign;   // 注释说「scale 用不到极小数」
    // 这个假设是错的：kv 块 amax = 1e-3 时 scale = 1e-3/127 = 7.9e-6，
    // 正是 half 的 denormal 范围。归零后 dequantize 得到 d=0，
    // 整块 32 个元素全部变成 0（rel_L2 = 1.0）。
    //
    // 与 kv_cache.cpp 里的同名函数保持一致（两处都必须正确，
    // 因为 quantize_i8_blocks 在 ops.cpp，kv_cache 有自己的一份）。
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xFF);
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp32 == 0) return static_cast<uint16_t>(sign);   // float 的零/denormal

    int32_t exp = exp32 - 127 + 15;

    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);   // inf

    if (exp > 0) {
        uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        // round-to-nearest-even
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
            ++m;
            if (m == 0x400u) {
                m = 0;
                ++exp;
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign |
                                     (static_cast<uint32_t>(exp) << 10) | m);
    }

    // denormal
    const int32_t shift = 1 - exp;
    // 守卫必须是 shift + 13 <= 31（即 shift <= 18），否则下面的
    // `full >> (shift + 13)` 和 `1u << (shift + 13)` 会 UB
    //（32 位移位计数 >= 32，x86 按 mod 32 折叠，结果全错）。
    //
    // shift >= 19 时值 < 2^-32，远小于 f16 最小非规格化数 2^-24，刷零即可。
    // 原来的守卫是 `shift > 24`，允许 shift 到 24 -> 移位 37 位 -> UB。
    if (shift > 18) return static_cast<uint16_t>(sign);
    const uint32_t full = mant | 0x800000u;
    const uint32_t m = full >> (shift + 13);
    const uint32_t rem_mask = (1u << (shift + 13)) - 1u;
    const uint32_t rem = full & rem_mask;
    const uint32_t half_pt = 1u << (shift + 12);
    uint32_t m2 = m;
    if (rem > half_pt || (rem == half_pt && (m & 1u) != 0u)) ++m2;
    if (m2 >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | m2);
}

float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? 0.0f : std::numeric_limits<float>::infinity();
    } else {
        const uint32_t b = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &b, 4);
    }
    return sign ? -v : v;
}

}  // namespace

void rms_norm(const float* x, const float* w, float* out, int32_t n,
              float eps) {
    // x 与 out 允许是同一块内存：先算完 ss 再写 out，没有读写冲突。
    // 调用方原本为此分配临时 vector，去掉后省掉每层 3 次 malloc/free。

    float ss = 0.0f;
    int32_t i = 0;
#ifdef DSV41_HAVE_AVX2
    {
        __m256 vacc = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            vacc = _mm256_fmadd_ps(vx, vx, vacc);
        }
        // 水平求和
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        ss = _mm_cvtss_f32(s4);
    }
#endif
    for (; i < n; ++i) ss += x[i] * x[i];

    const float rms = std::sqrt(ss / static_cast<float>(n) + eps);
    const float inv = rms != 0.0f ? 1.0f / rms : 0.0f;

    i = 0;
#ifdef DSV41_HAVE_AVX2
    const __m256 vinv = _mm256_set1_ps(inv);
    if (w) {
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            const __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vx, vinv));
        }
    }
#endif
    if (w) {
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (; i < n; ++i) out[i] = x[i] * inv;
    }
}

void silu(const float* x, float* out, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        const float v = x[i];
        out[i] = v / (1.0f + std::exp(-v));
    }
}

void swiglu(const float* gate, const float* up, float* out, int32_t n,
            float limit) {
    // 官方 model.py:843-850（Expert.forward）：
    //   gate = self.w1(x).float()
    //   up   = self.w3(x).float()
    //   if swiglu_limit > 0:
    //       up   = clamp(up,   min=-limit, max=+limit)   <- 双向
    //       gate = clamp(gate, max=+limit)               <- 只上限
    //   x = F.silu(gate) * up
    //
    // 类注释（model.py:833-834）也写明 up 双向、gate 只上限。
    //
    // 原实现只 clamp 了 gate 上限，完全没 clamp up —— 与官方不符。
    // 本函数被 expert_stream.cpp 的 forward_cpu 和 forward_gpu 两条路径使用，
    // 即影响每个路由专家的输出。
    const bool do_clamp = limit > 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        if (do_clamp) {
            if (g > limit) g = limit;            // gate 只限上限
            if (u > limit) u = limit;            // up 双向
            if (u < -limit) u = -limit;
        }
        out[i] = (g / (1.0f + std::exp(-g))) * u;
    }
}

void softmax(float* x, int32_t n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int32_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    if (sum <= 0.0) return;
    const float inv = static_cast<float>(1.0 / sum);
    for (int32_t i = 0; i < n; ++i) x[i] *= inv;
}

void vec_add(float* a, const float* b, int32_t n) {
    for (int32_t i = 0; i < n; ++i) a[i] += b[i];
}

float dot(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

void matvec(const float* W, const float* x, float* y, int32_t n_out,
            int32_t n_in) {
    for (int32_t r = 0; r < n_out; ++r) {
        y[r] = dot(W + static_cast<int64_t>(r) * n_in, x, n_in);
    }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// YaRN：与官方 model.py:368-389 的 precompute_freqs_cis 逐项对齐
// ---------------------------------------------------------------------------
//
// 官方（原文）：
//
//   freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
//   if original_seq_len > 0:
//       # the dim whose wavelength completes `rotations` turns over the training context
//       def corrected_dim(rotations):
//           return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
//
//       low  = max(math.floor(corrected_dim(beta_fast)), 0)
//       high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
//       ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low)
//               / max(high - low, 1e-3)).clamp(0, 1)
//       smooth = 1 - ramp
//       freqs = freqs / factor * (1 - smooth) + freqs * smooth
//
// 语义：第 i 对的波长 lambda_i = 2*pi*theta^(2i/dim)，也就是它转满一圈
// 需要多少 token。corrected_dim(r) 问的是「哪一个维度的波长等于
// original_seq_len / r」—— 在这段训练上下文里正好转 r 圈。
//   i <= low   -> 训练时已转过 >= beta_fast(32) 圈，高频，原样保留
//   i >= high  -> 训练时连 beta_slow(1) 圈都转不满，低频，频率除以 factor
//   中间       -> 线性 ramp，避开突变
//
// 旧实现的两个错误：
//   1. 阈值取 original_ctx/beta（单位 token），却去和波长比较；
//      正确量是维度下标（correction_range），不是波长。
//   2. 没有 floor/ceil 与 clamp，导致 ramp 恒为 1，YaRN 实际从未生效。
namespace {

/// 官方 corrected_dim()：转满 rotations 圈的维度下标。
double yarn_corrected_dim(double rotations, int32_t rot_dim, double base,
                          double original_ctx) {
    return static_cast<double>(rot_dim) *
           std::log(original_ctx / (rotations * 2.0 * 3.14159265358979323846)) /
           (2.0 * std::log(base));
}

}  // namespace

void yarn_correction_range(int32_t rot_dim, float theta, float beta_fast,
                           float beta_slow, int64_t original_ctx,
                           int32_t* low, int32_t* high) {
    const int32_t half = rot_dim / 2;
    int32_t lo = 0;
    int32_t hi = half > 0 ? half - 1 : 0;
    if (original_ctx > 0 && rot_dim > 0) {
        const double b = static_cast<double>(theta);
        const double o = static_cast<double>(original_ctx);
        lo = static_cast<int32_t>(
            std::max(std::floor(yarn_corrected_dim(static_cast<double>(beta_fast),
                                                   rot_dim, b, o)),
                     0.0));
        // 注意官方用的是 dim-1（不是 dim/2-1）：high 只是 ramp 的分母上界，
        // 超过 half 的值会让 ramp 永远到不了 1，必须照抄。
        hi = static_cast<int32_t>(
            std::min(std::ceil(yarn_corrected_dim(static_cast<double>(beta_slow),
                                                  rot_dim, b, o)),
                     static_cast<double>(rot_dim - 1)));
    }
    if (low) *low = lo;
    if (high) *high = hi;
}

float yarn_freq(int32_t i, int32_t rot_dim, float theta, float factor,
                float beta_fast, float beta_slow, int64_t original_ctx) {
    // 第 i 对的基角频率：1 / theta^(2i/rot_dim)
    const double inv_freq =
        1.0 / std::pow(static_cast<double>(theta),
                       static_cast<double>(2 * i) / static_cast<double>(rot_dim));
    if (original_ctx <= 0) return static_cast<float>(inv_freq);

    int32_t low = 0;
    int32_t high = 0;
    yarn_correction_range(rot_dim, theta, beta_fast, beta_slow, original_ctx,
                          &low, &high);

    // ramp = clamp((i - low) / max(high - low, 1e-3), 0, 1); smooth = 1 - ramp
    const double denom =
        std::max(static_cast<double>(high - low), 1e-3);
    double ramp = (static_cast<double>(i) - static_cast<double>(low)) / denom;
    ramp = std::min(1.0, std::max(0.0, ramp));
    const double smooth = 1.0 - ramp;

    // freqs/factor*(1-smooth) + freqs*smooth
    //   smooth=1 -> 原频率（高频段），smooth=0 -> 原频率/factor（低频段）
    const double f = inv_freq / static_cast<double>(factor) * (1.0 - smooth) +
                     inv_freq * smooth;
    return static_cast<float>(f);
}

void rope_inplace(float* vec, int32_t head_dim, int32_t rot_dim,
                  int64_t pos, float theta) {
    if (rot_dim <= 0 || rot_dim > head_dim) return;
    const int32_t half = rot_dim / 2;
    for (int32_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(theta,
                                           static_cast<float>(2 * i) /
                                               static_cast<float>(rot_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        // 配对：相邻 (2i, 2i+1)，与官方 model.py:392 一致。
        // （曾用前后半配对 i / i+half，那是 LLaMA 的约定，不是 DeepSeek 的）
        const float a = vec[2 * i];
        const float b = vec[2 * i + 1];
        vec[2 * i] = a * c - b * s;
        vec[2 * i + 1] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// KV 量化
// ---------------------------------------------------------------------------

void quantize_i8_blocks(const float* x, int8_t* out, int32_t n) {
    const int32_t nblocks = n / kKvQuantBlock;
    uint16_t* scales =
        reinterpret_cast<uint16_t*>(out + n);   // scale 区紧随其后
    for (int32_t b = 0; b < nblocks; ++b) {
        const float* src = x + static_cast<int64_t>(b) * kKvQuantBlock;
        float amax = 0.0f;
        for (int32_t i = 0; i < kKvQuantBlock; ++i)
            amax = std::max(amax, std::fabs(src[i]));
        const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        scales[b] = f2h(d);
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int8_t* dst = out + static_cast<int64_t>(b) * kKvQuantBlock;
        for (int32_t i = 0; i < kKvQuantBlock; ++i) {
            float v = src[i] * inv;
            v = std::max(-127.0f, std::min(127.0f, std::round(v)));
            dst[i] = static_cast<int8_t>(v);
        }
    }
}

void dequantize_i8_blocks(const int8_t* in, float* out, int32_t n) {
    const int32_t nblocks = n / kKvQuantBlock;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(in + n);
    for (int32_t b = 0; b < nblocks; ++b) {
        const float d = h2f(scales[b]);
        const int8_t* src = in + static_cast<int64_t>(b) * kKvQuantBlock;
        float* dst = out + static_cast<int64_t>(b) * kKvQuantBlock;
        for (int32_t i = 0; i < kKvQuantBlock; ++i)
            dst[i] = static_cast<float>(src[i]) * d;
    }
}

void quantize_i4_blocks(const float* x, uint8_t* out, int32_t n) {
    const int32_t nblocks = n / kKvQuantBlock;
    const int32_t packed = n / 2;
    uint16_t* scales = reinterpret_cast<uint16_t*>(out + packed);
    for (int32_t b = 0; b < nblocks; ++b) {
        const float* src = x + static_cast<int64_t>(b) * kKvQuantBlock;
        float amax = 0.0f;
        for (int32_t i = 0; i < kKvQuantBlock; ++i)
            amax = std::max(amax, std::fabs(src[i]));
        const float d = amax > 0.0f ? amax / 7.0f : 0.0f;
        scales[b] = f2h(d);
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* dst = out + static_cast<int64_t>(b) * (kKvQuantBlock / 2);
        for (int32_t i = 0; i < kKvQuantBlock; i += 2) {
            float v0 = src[i] * inv;
            float v1 = src[i + 1] * inv;
            v0 = std::max(-7.0f, std::min(7.0f, std::round(v0)));
            v1 = std::max(-7.0f, std::min(7.0f, std::round(v1)));
            // 4-bit 补码存入两半
            const uint8_t a = static_cast<uint8_t>(static_cast<int8_t>(v0) & 0x0F);
            const uint8_t c = static_cast<uint8_t>(static_cast<int8_t>(v1) & 0x0F);
            dst[i / 2] = static_cast<uint8_t>(a | (c << 4));
        }
    }
}

void dequantize_i4_blocks(const uint8_t* in, float* out, int32_t n) {
    const int32_t nblocks = n / kKvQuantBlock;
    const int32_t packed = n / 2;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(in + packed);
    for (int32_t b = 0; b < nblocks; ++b) {
        const float d = h2f(scales[b]);
        const uint8_t* src = in + static_cast<int64_t>(b) * (kKvQuantBlock / 2);
        float* dst = out + static_cast<int64_t>(b) * kKvQuantBlock;
        for (int32_t i = 0; i < kKvQuantBlock; i += 2) {
            const uint8_t byte = src[i / 2];
            // 4-bit 补码还原为 -8..7
            int8_t lo = static_cast<int8_t>(byte & 0x0F);
            int8_t hi = static_cast<int8_t>((byte >> 4) & 0x0F);
            if (lo > 7) lo = static_cast<int8_t>(lo - 16);
            if (hi > 7) hi = static_cast<int8_t>(hi - 16);
            dst[i] = static_cast<float>(lo) * d;
            dst[i + 1] = static_cast<float>(hi) * d;
        }
    }
}

}  // namespace dsv41
