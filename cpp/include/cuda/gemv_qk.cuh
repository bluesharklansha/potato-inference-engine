// ============================================================================
// gemv_qk.cuh —— Q6_K / Q5_K 的 GPU GEMV
//
// 为什么需要这个：
//   实测 V4.1 每 token 要读 7.78 GB 权重，其中注意力占 50.6%（3936 MB），
//   而注意力用的是 Q6_K（层 0-26）和 Q5_K（层 27-39）。
//   现有的 iq1s.cu 只覆盖 IQ1_S（专家），覆盖不到这半壁江山。
//
// 设计：
//   与 iq1s.cu 一致，只做 GEMV（一 token 一次），不做 GEMM。
//   每个 block 处理若干输出行，block 内线程沿着输入维累加。
//
//   Q6_K 每块 256 权重 / 210 字节，分 2 个 128 半块，
//   每半块 4 个 32 权重子块共用 scale，共 16 个 int8 scale。
//   值 = d * scale[is] * (q - 32)，q 占 6 bit（低 4 bit 在 ql，高 2 bit 在 qh）。
//
//   Q5_K 每块 256 权重 / 176 字节，8 个 32 权重子块，
//   每子块有独立的 6-bit d 与 6-bit m，值 = d_sub * q - m_sub * dmin。
//   q 占 5 bit（低 4 bit 在 qs，高 1 bit 在 qh）。
//
// 精度目标：
//   GPU 结果与 CPU dequant_by_type 的差异应只来自 float 累加顺序，
//   相对误差 < 1e-4 量级。测试里会做逐元素比对。
// ============================================================================
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace dsv41 {
namespace cuda {

// Q6_K 块，严格 210 字节
struct alignas(2) BlockQ6K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

// Q5_K 块，严格 176 字节
struct alignas(2) BlockQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K must be 176 bytes");

constexpr int kQKBlockElems = 256;
constexpr int kQ6KBlockBytes = 210;
constexpr int kQ5KBlockBytes = 176;

/// Q6_K 的 GEMV：y = W * x
///
/// weights: 行主序，每行 n_cols 个权重（n_cols 必须是 256 的倍数）
/// x:       长度 n_cols 的输入
/// y:       长度 n_rows 的输出
cudaError_t gemv_q6k(const BlockQ6K* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream = 0);

/// Q5_K 的 GEMV
/// Q6_K 的 multirow 版：一个 block 处理 4 行。
///
/// 为什么需要：wq_b(1280->32768) 的 nblk 只有 5，
/// 旧实现每行一个 block，32768 个 block 每个仅几个线程，
/// 显存事务凑不满，实测 3.89 GB/s（multirow 11.42）。
///
/// 数值与 gemv_q6k 逐位一致（每行内部累加次序不变）。
cudaError_t gemv_q6k_multi(const BlockQ6K* weights, const float* x, float* y,
                           int32_t n_rows, int32_t n_cols,
                           cudaStream_t stream);

cudaError_t gemv_q5k(const BlockQ5K* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream = 0);

/// x-batched Q5_K：一批 n_tok 个 token 共用同一份权重，权重流量降为 1/T。
///
///   x 布局 [n_tok][n_cols]（row-major，token 一行）
///   y 布局 [n_tok][n_rows]
///
/// 每个 (token, row) 的累加次序与 gemv_q5k 完全一致 -> 结果逐位相同。
/// 用途：prefill 时把 attention 投影从「每 token 读一遍权重」变成「读一遍算 4 个」。
cudaError_t gemv_q5k_batched(const BlockQ5K* weights, const float* x, float* y,
                             int32_t n_rows, int32_t n_cols, int32_t n_tok,
                             cudaStream_t stream = 0);

/// 单行反量化（供测试比对）
cudaError_t dequant_q6k_row(const BlockQ6K* src, float* dst, int32_t n_cols,
                            cudaStream_t stream = 0);
cudaError_t dequant_q5k_row(const BlockQ5K* src, float* dst, int32_t n_cols,
                            cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace dsv41
