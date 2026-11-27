// rope_freq.hpp -- RoPE 频率（含 YaRN 分段缩放）
//
// 官方 model.py:368-389 precompute_freqs_cis：
//   freqs = 1 / base ** (arange(0, dim, 2) / dim)
//   if original_seq_len > 0:                      # 只有 compress_ratio>0 的层
//       low/high = corrected_dim(beta_fast) / corrected_dim(beta_slow)
//       ramp  = clamp((i - low) / (high - low), 0, 1)
//       freqs = freqs / factor * ramp + freqs * (1 - ramp)
//
// 本模型 original_seq_len=65536、factor=16、beta_fast=32、beta_slow=1；
// compress_ratio>0 的层用 theta=compress_rope_theta(160000)+YaRN，
// compress_ratio==0 的层用 theta=rope_theta(10000)、无 YaRN。
//
// 原实现（attention_forward.cpp 的 RopeCache::ensure 与 csa2_compress.cpp 的
// rope_tail）只做了第一行，**漏掉 YaRN**，导致 38 层的 q/kv/压缩 latent/index key
// 旋转角度偏差随位置线性增长（pos=3 时 1e-4，pos=512 时 ~4e-2，长上下文彻底错）。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dsv41 {

/// 第 i 个旋转对的频率。i ∈ [0, rot_dim/2)。
///
/// original_seq_len <= 0 时与旧实现完全一致（纯 1/theta^(2i/rot_dim)）。
/// 调用方应按官方语义传：compress_ratio>0 -> (160000, 65536)，
/// compress_ratio==0 -> (10000, 0)。
inline float rope_freq_yarn(int32_t i, int32_t rot_dim, float theta,
                            int64_t original_seq_len, float factor,
                            float beta_fast = 32.0f, float beta_slow = 1.0f) {
    const float base = 1.0f / std::pow(
        theta, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
    if (original_seq_len <= 0) return base;

    auto corrected_dim = [&](float rotations) {
        return static_cast<float>(rot_dim) *
               std::log(static_cast<float>(original_seq_len) /
                        (rotations * 2.0f * 3.14159265358979323846f)) /
               (2.0f * std::log(theta));
    };
    const int32_t low =
        std::max(static_cast<int32_t>(std::floor(corrected_dim(beta_fast))), 0);
    const int32_t high = std::min(
        static_cast<int32_t>(std::ceil(corrected_dim(beta_slow))), rot_dim - 1);
    const float ramp = std::min(
        std::max((static_cast<float>(i) - static_cast<float>(low)) /
                     std::max(static_cast<float>(high - low), 1e-3f),
                 0.0f), 1.0f);
    const float smooth = 1.0f - ramp;
    return base / factor * (1.0f - smooth) + base * smooth;
}

}  // namespace dsv41
