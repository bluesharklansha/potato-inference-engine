// ============================================================================
// fp8.hpp —— E4M3 / E5M2 浮点 8 位编解码
//
// 为什么要这个：
//   官方 model.py 的 KV cache 用 fp8（E4M3）做激活量化，
//   compress_kv 用 fp4（E2M1）+ E4M3 scale。
//   我们的 KV cache 目前用 int8/int4，与官方不一致。
//   补上 E4M3 后可以对齐官方的 KV 精度策略。
//
// 格式定义（OCP FP8 标准，与 NVIDIA/DeepSeek 一致）：
//
//   E4M3: 符号 1 + 阶码 4 + 尾数 3   偏移 7
//     最大值 = 448（0x7E = 2^8 * 1.75 = 448；0x7F 是 NaN）
//     没有无穷大，0x7F/0xFF 为 NaN
//     bias = 7
//
//   E5M2: 符号 1 + 阶码 5 + 尾数 2   偏移 15
//     最大值 = 57344，有 inf/NaN（与 IEEE 半精度同构）
//     bias = 15
//
// 注意：E4M3 的阶码全 1（15）不再是 inf，而是正常数值，
// 只有尾数全 1（0x7F）才是 NaN。这是它和 IEEE 格式最大的区别，
// 写解码器时最容易搞错。
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>

namespace dsv41 {

/// float -> E4M3（返回 8 bit）
///
/// 内联 + 位运算实现（与原 std::pow / std::frexp / std::lround 版本逐位一致）。
/// 原因：act_quant 在 wo_a 每层对 32768 个输出做一次量化-反量化，
/// 原实现每元素一次 std::pow（解码）+ frexp/lround（编码）实测 70 ms/token；
/// 放进头文件内联后 act_quant 内层循环可用位运算/流水线。
inline uint8_t f32_to_e4m3(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    // NaN -> 0x7F（与原 std::isnan 分支一致，符号位忽略）
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7Fu;
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t u = bits & 0x7FFFFFFFu;   // |v| 的位模式

    // 溢出饱和到 448（E4M3 最大可表示值）—— 含 ±inf
    if (u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    // 下溢到 0：|v| < 2^-10
    if (u < 0x3A800000u) return static_cast<uint8_t>(sign);

    // 非正规区间：[2^-10, 2^-6)
    if (u < 0x3C800000u) {
        float a;
        std::memcpy(&a, &u, 4);
        // 原实现 std::lround(a * 512)：正数 half-away-from-zero。
        // 在 double 里做 `a*512 + 0.5` 精确（a 的 24 位尾数 + 半个整数
        // 仍 < 53 位），不会出现 float 加 0.5 的二次舍入。
        const double x = static_cast<double>(a) * 512.0 + 0.5;
        uint32_t mant = static_cast<uint32_t>(x);
        if (mant > 7u) mant = 7u;
        return static_cast<uint8_t>(sign | mant);
    }

    // 正规区间：原实现 = frexp + lround(frac*8)，这里用整数位运算做
    // 等价舍入：(mant_bits + 2^19) >> 20。
    const uint32_t E = (bits >> 23) & 0xFFu;
    const uint32_t mb = bits & 0x7FFFFFu;
    uint32_t exp_field = E - 120u;   // E - 127 + 7
    uint32_t mant = (mb + 0x80000u) >> 20;
    if (mant >= 8u) {
        mant = 0;
        ++exp_field;
        if (exp_field > 0x0Fu) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
    }
    if (exp_field > 0x0Fu) exp_field = 0x0Fu;
    return static_cast<uint8_t>(sign | (exp_field << 3) | mant);
}

/// E4M3 -> float（位构造；与原 (1+m/8)*pow(2,e-7) 逐位一致）
inline float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;

    // E4M3 的特殊之处：
    //   阶码 15（全 1）**不是** inf，而是正常数值
    //   只有 0x7F / 0xFF（阶码全 1 且尾数全 1）是 NaN
    if (exp == 0x0Fu && mant == 0x07u) {
        const uint32_t nan_bits = 0x7FC00000u;
        float nan_v;
        std::memcpy(&nan_v, &nan_bits, 4);
        return nan_v;
    }

    float v;
    if (exp == 0) {
        // 非正规数：mant * 2^-9
        v = static_cast<float>(mant) * (1.0f / 512.0f);
    } else {
        const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

/// float -> E5M2
uint8_t f32_to_e5m2(float v);

/// E5M2 -> float
float e5m2_to_f32(uint8_t b);

// ---------------------------------------------------------------------------
// E8M0：8 位纯指数，无符号位、无尾数
//
// DeepSeek V4.1 用 F8_E8M0 作为 FP8 权重的 block scale。
//   value = 2^(b - 127)
//   b=127 -> 1.0, b=128 -> 2.0, b=126 -> 0.5
//   b=255 -> NaN
//
// 为什么是这个格式：scale 只需覆盖 2 的幂次，8 位指数给出
// 2^-127 .. 2^127 的动态范围，且乘法退化为指数相加，硬件友好。
// ---------------------------------------------------------------------------

/// E8M0 -> float（scale 值）
inline float e8m0_to_f32(uint8_t b) {
    if (b == 255) {
        // E8M0 的 255 表示 NaN；用位模式构造，避免编译期除零告警
        const uint32_t nan_bits = 0x7FC00000u;
        float nan_v;
        std::memcpy(&nan_v, &nan_bits, sizeof(nan_v));
        return nan_v;
    }
    // 2^(b-127)：E8M0 的 bias 是 127，和 IEEE float 的指数 bias 相同，
    // 所以直接把 b 放进 float 的指数位即可。
    const uint32_t bits = static_cast<uint32_t>(b) << 23;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// float -> E8M0（只保留指数，四舍五入到最近的 2 的幂）
uint8_t f32_to_e8m0(float v);

/// E4M3 可表示的最大值（448.0）
constexpr float kE4M3Max = 448.0f;
/// E4M3 的最小正规数（2^-6 = 0.015625）
constexpr float kE4M3MinNormal = 0.015625f;
/// E4M3 的最小非零非正规数（2^-9 = 0.001953125）
constexpr float kE4M3MinSubnormal = 0.001953125f;

}  // namespace dsv41
