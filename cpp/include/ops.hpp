// ============================================================================
// ops.hpp —— 基础算子（CPU 参考实现）
//
// 这些是**正确性基准**，不是生产路径。生产路径是 CUDA kernel；
// 但 CPU 版本必须存在，理由有三个：
//   1. GPU 内核的数值要用它对拍
//   2. 没有可用 GPU 时能降级跑通（很慢，但正确）
//   3. 分层搬运的调度逻辑可以在 CPU 上先验证
//
// 全部单精度，行主序，不做 SIMD（可读性优先）。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

/// x = x * rsqrt(mean(x^2) + eps) * w
///
/// V4.1 的 rms_norm_eps = 1e-20（config 里是 9.99e-21），
/// 比常见模型小几个数量级，这里按传入值处理，不写死。
void rms_norm(const float* x, const float* w, float* out, int32_t n,
              float eps);

/// SwiGLU: out = silu(g) * u
///
/// V4.1 的 gate 需要 clamp：官方 model.py 的 Expert 用 swiglu_limit=10.0，
/// GGUF 元数据里对应 deepseek41.swiglu_clamp_exp = [10.0] * 40。
/// limit <= 0 表示不 clamp。
void swiglu(const float* gate, const float* up, float* out, int32_t n,
            float limit = 10.0f);

/// 逐元素 silu: x * sigmoid(x)
void silu(const float* x, float* out, int32_t n);

/// softmax（就地，数值稳定）
void softmax(float* x, int32_t n);

/// 原地加：a += b
void vec_add(float* a, const float* b, int32_t n);

/// 点积
float dot(const float* a, const float* b, int32_t n);

/// 线性层 y = W * x，W 为 [n_out, n_in] 行主序
void matvec(const float* W, const float* x, float* y, int32_t n_out,
            int32_t n_in);

// ---------------------------------------------------------------------------
// RoPE
//
// V4.1 的注意力分两部分：
//   nope 部分（head_dim - qk_rope_head_dim = 512 - 64 = 448）不旋转
//   rope 部分（64 维）按 YaRN 缩放旋转
//
// 这里只实现「对指定维段施加旋转」，不假设整体都是 rope。
// ---------------------------------------------------------------------------

/// 对单头的 rope 部分施加旋转。
/// **仅测试用**。生产路径不调用这个函数。
///
/// 生产路径的 RoPE 在 `attention_forward.cpp` 的 `rope_tail()` 里，
/// 它走 `RopeCache::ensure()` 缓存频率表，比这里逐个重算快得多。
/// 保留本函数是为了 `test_ops.cpp` 有一个独立的参考实现可以对拍。
///
/// vec 指向该头的起始（长度 head_dim）；
/// rot_dim 是参与旋转的维数（V4.1 为 64）；
/// pos 是 token 位置；
/// theta 是基频（rope_theta=10000；压缩层用 compress_rope_freq_base=160000）。
/// 原地修改。
void rope_inplace(float* vec, int32_t head_dim, int32_t rot_dim,
                  int64_t pos, float theta);

/// YaRN 缩放的频率修正（**参考实现，非生产路径**）。
///
/// ★ 2026-11 审计：这个函数原来是错的，而且是死代码（0 调用点）。
///
/// 原实现把两个和值都算错了：
///   1. 直接拿 `original_ctx / beta_fast` 当波长阈值（单位是 token），
///      而正确的 `corrected_dim()` 是「在这个 token 数内转过 beta 圈的维度序号」，
///      单位是**维度下标**，不是波长。
///   2. 用连续波长比较，官方是整数维下标比较 floor/ceil 后的区间。
///   结果 low/high 变成 2048/65536 个 token，比 i=0 的波长 6.28 大三个数量级，
///   于是 ramp 恒为 1 —— 函数永远返回纯 RoPE 的频率，YaRN 从未生效过。
///
/// **即将启用**。目前全仓库 0 调用，但它是 YaRN 外推的正确实现。
///
/// 为什么必须用：GGUF 元数据
///   deepseek41.context_length                      = 1048576
///   deepseek41.rope.scaling.original_context_length = 65536
///   1048576 / 65536 = 16.0 = config 的 rope_factor
/// 而生产路径的 `RopeCache::ensure` 用的是纯 `1/theta^(2i/d)`，没有 YaRN。
///
/// 短上下文（pos << 65536）两者接近，所以现在测不出差异；
/// pos 接近或超过 65536 时，i >= correction_range[0] 的那一半维度会完全错位。
/// 现在与官方 model.py:376-386 的 `precompute_freqs_cis` 逐项对齐，
/// 对拍见 tools/yarn_diff.cpp（与 F:\DSH工作区\yarn-check\ 的 Python 参考对拍）。
///
/// V4.1: factor=16, beta_fast=32, beta_slow=1, original_ctx=65536。
/// original_ctx <= 0 表示不启用 YaRN（等价于官方 `original_seq_len = 0`）。
/// 返回第 i 对维度的实际角频率。
float yarn_freq(int32_t i, int32_t rot_dim, float theta, float factor,
                float beta_fast, float beta_slow, int64_t original_ctx);

/// YaRN 的 ramp 区间 [low, high]（整数维度下标，闭区间语义见实现）。
///
/// 官方 model.py:378-383：
///   corrected_dim(rotations) = dim*log(original_seq_len/(rotations*2*pi))/(2*log(base))
///   low  = max(floor(corrected_dim(beta_fast)), 0)
///   high = min( ceil(corrected_dim(beta_slow)), dim-1)
///
/// i <= low 的 pair 保持原频率，i >= high 的 pair 频率除以 factor，中间线性过渡。
/// 调试/报告中用它说明「从第几对开始与纯 RoPE 不同」。
void yarn_correction_range(int32_t rot_dim, float theta, float beta_fast,
                           float beta_slow, int64_t original_ctx,
                           int32_t* low, int32_t* high);

// ---------------------------------------------------------------------------
// KV 混合精度量化（行内，供缓存使用）
//
// 用户要求 K 与 V 可独立设精度，且支持按位置分段。
// 这里给对称的 per-block scale 量化，block 大小固定 32。
// ---------------------------------------------------------------------------

constexpr int kKvQuantBlock = 32;

/// 把 n 个 float 量化为 int8（每 32 个一个 fp16 scale）。
/// out 需要 n 字节 + (n/32)*2 字节的 scale 区，
/// 布局：先全部 int8，再全部 scale。
void quantize_i8_blocks(const float* x, int8_t* out, int32_t n);

/// 反量化回 float
void dequantize_i8_blocks(const int8_t* in, float* out, int32_t n);

/// 量化到 4-bit（两两打包进一字节）。out 需要 n/2 字节 + (n/32)*2 scale。
void quantize_i4_blocks(const float* x, uint8_t* out, int32_t n);
void dequantize_i4_blocks(const uint8_t* in, float* out, int32_t n);

}  // namespace dsv41
