// ============================================================================
// fp8.cpp
// ============================================================================
#include "fp8.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace dsv41 {

namespace {

constexpr uint32_t kF32SignMask = 0x80000000u;
constexpr uint32_t kF32ExpMask  = 0x7F800000u;
constexpr uint32_t kF32MantMask = 0x007FFFFFu;

constexpr int kE4M3Bias = 7;
constexpr int kE5M2Bias = 15;

float bits_to_f32(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

uint32_t f32_to_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

}  // namespace

float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;

    // E4M3 的特殊之处：
    //   阶码 15（全 1）**不是** inf，而是正常数值
    //   只有 0x7F / 0xFF（阶码全 1 且尾数全 1）是 NaN
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    float v;
    if (exp == 0) {
        // 非正规数：value = mant / 8 * 2^(1-bias)
        v = static_cast<float>(mant) / 8.0f *
            std::pow(2.0f, static_cast<float>(1 - kE4M3Bias));
    } else {
        v = (1.0f + static_cast<float>(mant) / 8.0f) *
            std::pow(2.0f, static_cast<float>(static_cast<int>(exp) - kE4M3Bias));
    }
    return sign ? -v : v;
}

uint8_t f32_to_e4m3(float v) {
    // NaN -> 0x7F
    if (std::isnan(v)) return 0x7Fu;

    const uint32_t bits = f32_to_bits(v);
    const uint32_t sign = (bits & kF32SignMask) ? 1u : 0u;
    const float a = std::fabs(v);

    // 溢出饱和到 448（E4M3 最大可表示值）
    if (a >= kE4M3Max) {
        return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    }
    // 下溢到 0
    if (a < kE4M3MinSubnormal / 2.0f) {
        return static_cast<uint8_t>(sign << 7);
    }

    // 非正规区间：[minSub/2, minNormal)
    if (a < kE4M3MinNormal) {
        // mant = round(a / (minSub))
        uint32_t mant = static_cast<uint32_t>(std::lround(a / kE4M3MinSubnormal));
        if (mant > 7) mant = 7;
        return static_cast<uint8_t>((sign << 7) | mant);
    }

    // 正规区间
    int e = 0;
    float m = std::frexp(a, &e);          // a = m * 2^e, m in [0.5,1)
    int exp_field = e - 1 + kE4M3Bias;    // a = 1.xxx * 2^(e-1)

    if (exp_field <= 0) {
        // 退化到非正规
        const float scaled = a / kE4M3MinSubnormal;
        uint32_t mant = static_cast<uint32_t>(std::lround(scaled));
        if (mant > 7) mant = 7;
        return static_cast<uint8_t>((sign << 7) | mant);
    }
    if (exp_field > 0x0F) exp_field = 0x0F;

    // 尾数：m 的 [0.5,1) 部分对应 1.xxx 的 xxx
    float frac = (m * 2.0f) - 1.0f;       // in [0,1)
    uint32_t mant = static_cast<uint32_t>(std::lround(frac * 8.0f));

    if (mant >= 8) {
        mant = 0;
        ++exp_field;
        if (exp_field > 0x0F) {
            // 进位到最大
            return static_cast<uint8_t>((sign << 7) | 0x7Eu);
        }
    }

    return static_cast<uint8_t>((sign << 7) |
                                (static_cast<uint32_t>(exp_field) << 3) | mant);
}

float e5m2_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 2) & 0x1Fu;
    const uint32_t mant = b & 0x03u;

    if (exp == 0x1Fu) {
        if (mant == 0) {
            return sign ? -std::numeric_limits<float>::infinity()
                        : std::numeric_limits<float>::infinity();
        }
        return std::numeric_limits<float>::quiet_NaN();
    }

    float v;
    if (exp == 0) {
        v = static_cast<float>(mant) / 4.0f *
            std::pow(2.0f, static_cast<float>(1 - kE5M2Bias));
    } else {
        v = (1.0f + static_cast<float>(mant) / 4.0f) *
            std::pow(2.0f, static_cast<float>(static_cast<int>(exp) - kE5M2Bias));
    }
    return sign ? -v : v;
}

uint8_t f32_to_e5m2(float v) {
    if (std::isnan(v)) return 0x7Fu;

    const uint32_t bits = f32_to_bits(v);
    const uint32_t sign = (bits & kF32SignMask) ? 1u : 0u;
    const float a = std::fabs(v);

    constexpr float kMax = 57344.0f;
    if (std::isinf(a) || a >= kMax) {
        return static_cast<uint8_t>((sign << 7) | 0x7Cu);   // inf
    }
    const float min_sub = std::ldexp(1.0f, 1 - kE5M2Bias - 2);   // 2^-16
    if (a < min_sub / 2.0f) {
        return static_cast<uint8_t>(sign << 7);
    }

    if (a < std::ldexp(1.0f, 1 - kE5M2Bias)) {
        uint32_t mant = static_cast<uint32_t>(std::lround(a / min_sub));
        if (mant > 3) mant = 3;
        return static_cast<uint8_t>((sign << 7) | mant);
    }

    int e = 0;
    float m = std::frexp(a, &e);
    int exp_field = e - 1 + kE5M2Bias;
    if (exp_field <= 0) {
        uint32_t mant = static_cast<uint32_t>(std::lround(a / min_sub));
        if (mant > 3) mant = 3;
        return static_cast<uint8_t>((sign << 7) | mant);
    }
    if (exp_field > 0x1E) exp_field = 0x1E;

    float frac = (m * 2.0f) - 1.0f;
    uint32_t mant = static_cast<uint32_t>(std::lround(frac * 4.0f));
    if (mant >= 4) {
        mant = 0;
        ++exp_field;
        if (exp_field > 0x1E) return static_cast<uint8_t>((sign << 7) | 0x7Cu);
    }
    return static_cast<uint8_t>((sign << 7) |
                                (static_cast<uint32_t>(exp_field) << 2) | mant);
}

uint8_t f32_to_e8m0(float v) {
    if (v <= 0.0f) return 0;                 // 非正数钳到最小
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFF;
    // 尾数非零时向上取整到下一个 2 的幂，保证 scale 不会偏小
    const uint32_t frac = bits & 0x7FFFFF;
    uint32_t e = exp;
    if (frac != 0 && e < 254) ++e;
    if (e > 254) e = 254;
    return static_cast<uint8_t>(e);
}

}  // namespace dsv41
