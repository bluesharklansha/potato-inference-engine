// ============================================================================
// iq1s.cuh -- IQ1_S 反量化与 GEMV 的 CUDA 接口
//
// IQ1_S 的内存布局（GGML 定义，每块 256 个权重 / 50 字节）：
//
//   struct block_iq1_s {
//       ggml_half d;              // 2 B   fp16 块缩放
//       uint8_t   qs[32];         // 32 B  每个字节装 8 个 1-bit 符号
//       uint16_t  scales[8];      // 16 B  8 个 2-bit 网格索引 + 偏移
//   };                            // 合计 50 B
//
// 展开方式（ggml 的 dequantize_row_iq1_s）：
//   权重 = 网格值(由 2-bit 索引查 16 项表) * 符号(+-1) * d
//
// 本文件只做 GEMV（矩阵-向量乘），因为 MoE 解码时的路由是
// 少量 token x 大专家矩阵，用不上 GEMM。
//
// 三值量化（TQ1_0/TQ2_0）留口不做。
// ============================================================================
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace dsv41 {
namespace cuda {

// IQ1_S 块结构，严格 50 字节。
// 用 alignas(2) 而非 1，因为 d 是 fp16 需要 2 字节对齐。
struct alignas(2) BlockIQ1S {
    uint16_t d;          // fp16 块缩放
    uint8_t  qs[32];     // 符号位打包
    uint16_t scales[8];  // 2-bit 网格索引 + 高位
};

static_assert(sizeof(BlockIQ1S) == 50, "BlockIQ1S must be 50 bytes");

constexpr int kIQ1SBlockElems = 256;
constexpr int kIQ1SBlockBytes = 50;

// 一次 GEMV 调用的描述。
struct GemvIq1sDesc {
    const BlockIQ1S* weights;  // 行主序，每行 n_cols 个权重
    const float*     x;        // 输入向量，长度 n_cols
    float*           y;        // 输出向量，长度 n_rows
    int32_t n_rows = 0;
    int32_t n_cols = 0;
};

// 计算 y = W * x，W 为 IQ1_S 量化矩阵。
// 返回 cudaError_t，调用方负责检查。stream 为 0 表示默认流。
cudaError_t gemv_iq1s(const GemvIq1sDesc& desc, cudaStream_t stream = 0);

// 把一行（n_cols 个）IQ1_S 权重反量化为 float。仅供测试比对。
cudaError_t dequant_iq1s_row(const BlockIQ1S* src, float* dst,
                             int32_t n_cols, cudaStream_t stream = 0);

// 查询可用设备数。
int device_count();

// 打印设备信息。失败返回 false。
bool describe_device(int index, char* buf, int buf_len);

}  // namespace cuda
}  // namespace dsv41
