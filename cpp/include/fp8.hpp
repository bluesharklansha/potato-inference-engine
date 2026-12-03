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
uint8_t f32_to_e4m3(float v);

/// E4M3 -> float
float e4m3_to_f32(uint8_t b);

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
