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

#pragma once

#include <cmath>
#include <cstdint>

#include "fp8.hpp"

namespace dsv41 {

/// 把 x[i] 按 block 量化到 e4m3 再反量化，原地写回。
///
/// n 必须能被 block 整除。
/// round_scale=true 时 scale 取 2 的幂（对应 scale_fmt 非空的 MXFP 路径）。
inline void act_quant_dequant_inplace(float* x, int32_t n, int32_t block,
                                      bool round_scale = false) {
    if (x == nullptr || n <= 0 || block <= 0) return;
    constexpr float kFp8Max = 448.0f;
    constexpr float kInv = 1.0f / kFp8Max;

    for (int32_t base = 0; base + block <= n; base += block) {
        float* p = x + base;

        // amax = max(|x|)
        float amax = 0.0f;
        for (int32_t i = 0; i < block; ++i) {
            const float v = std::fabs(p[i]);
            if (v > amax) amax = v;
        }
        // kernel.py:76 —— 下界 1e-4，避免除零
        if (amax < 1e-4f) amax = 1e-4f;

        float s = amax * kInv;
        if (round_scale) {
            // fast_round_scale：向上取到 2 的幂（MXFP 的 UE8M0 语义）
            s = std::exp2(std::ceil(std::log2(s)));
        }
        const float inv_s = 1.0f / s;

        for (int32_t i = 0; i < block; ++i) {
            float q = p[i] * inv_s;
            if (q > kFp8Max) q = kFp8Max;
            if (q < -kFp8Max) q = -kFp8Max;
            // 量化到 e4m3 再反量化：模拟官方 inplace 路径
            const float dq = e4m3_to_f32(f32_to_e4m3(q));
            p[i] = dq * s;
        }
    }
}

}  // namespace dsv41
