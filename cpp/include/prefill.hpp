// ============================================================================
// prefill.hpp —— 批量 prefill
//
// 当前 prefill 是「逐 token 调 forward_token」，功能正确但慢：
// 每个 token 都要完整反量化全部注意力权重。
//
// 批量 prefill 优化的是**权重复用**：一次反量化一行权重，同时算多个 token
// 的点积。对 matvec 来说，权重读取占总成本 95% 以上，所以复用收益接近
// token 数倍。
//
// 本实现的范围：
//   - 批量 matvec（matmul_quant）：一次反量化，算 B 个 token
//   - 批量 RMS norm / 残差 / SwiGLU
//   - 注意力仍然逐 token（滑窗 + 压缩，因果性使批量收益有限）
//   - MoE 仍逐 token（每 token 路由到不同专家，无法批量）
//
// 所以实际加速比接近「注意力部分的 B 倍」，整体约 1.3–1.8 倍。
// 若要把 MoE 也批量，需要按专家分组重排 token（scatter/gather），
// 那是更复杂的工程，此处不做。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

namespace dsv41 {

/// y[b][o] = Σ_i W[o][i] * x[b][i]，B 个输入共享一次权重反量化。
///
/// x:     [B, n_in] 行主序
/// y:     [B, n_out] 行主序
/// scratch: 反量化行缓冲（长度 n_in）
///
/// 与逐 token 调 matvec_quant 相比，结果应**逐位一致**（同样的累加顺序），
/// 但少读 B-1 次权重。
bool matmul_quant(const QuantWeight& w, const float* x, int32_t B, float* y,
                  std::vector<float>* scratch);

/// 批量 RMS norm（逐行独立）
void rms_norm_batch(const float* x, const float* weight, float* y, int32_t B,
                    int32_t n, float eps);

/// 批量 SwiGLU（逐元素）
void swiglu_batch(const float* gate, const float* up, float* y, int32_t total,
                  float limit);

/// 批量残差累加：acc[b][i] += scale * v[b][i]
void axpy_batch(float* acc, const float* v, float scale, int32_t total);

}  // namespace dsv41
