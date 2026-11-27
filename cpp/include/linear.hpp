// ============================================================================
// linear.hpp —— 量化权重上的矩阵乘法与嵌入层
//
// 张量形状约定（实测 GGUF）：
//
//   attn_q_a.weight        (5120, 1280)      in=5120 out=1280
//   attn_q_b.weight        (1280, 32768)     in=1280 out=64*512
//   attn_kv.weight         (5120, 512)       in=5120 out=512
//   attn_output_a.weight   (4096, 8192)      块对角：8 组，每组 (512, 1024)
//   attn_output_b.weight   (8192, 5120)      in=8*1024 out=5120
//   ffn_gate_inp.weight    (5120, 384)       MoE gate，F32
//   ffn_*_shexp.weight     (5120, 2304)      共享专家
//   ffn_*_exps.weight      (5120, 2304, 384) 路由专家，最后一维是专家号
//   token_embd.weight      (5120, 129280)    [dim, vocab]
//   output.weight          (5120, 129280)    [dim, vocab]
//   hc_attn_fn.weight      (20480, 24)       [hc_mult*dim, mix_size]
//
// ★ 重要：`hc_*_fn` 是 (20480, 24)，即 [hc*dim, mix_size]，
//   而我之前在 mhc.hpp 里假设成 [mix_size, hc*dim]。**顺序相反。**
//   见 mhc.hpp 的注释修正。
//
// GGUF 的维度顺序是「dims[0] 变化最快」，所以 shape=(a, b) 的权重
// 逻辑上是 [out=b][in=a] 的行主序矩阵：元素 (o, i) 在 (i, o)。
// matvec 时 y[o] = Σ_i W[i + o*a] * x[i]
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

/// 前向声明：GPU 侧的权重句柄（定义在 gpu_weights.hpp）
struct GpuTensor;

/// 一个量化权重的只读视图。
///
/// 不做反量化到 float 的完整拷贝（那会让 107 GiB 专家变成 1 TB），
/// 而是按行解压到临时缓冲再做点积。
struct QuantWeight {
    const uint8_t* data = nullptr;
    int32_t type_id = 0;
    int64_t n_in = 0;      // 每行的输入维（dims[0]）
    int64_t n_out = 0;     // 行数（dims[1] 或更高维的乘积）

    /// 可选的 GPU 副本。
    ///
    /// 非空且类型受支持时，matvec_quant 会自动走 GPU；
    /// 为空则走 CPU 逐行反量化。
    ///
    /// 为什么放在这里而不是改所有调用点：
    ///   matvec_quant 有 15 处调用（attention/csa2/engram/moe/linear），
    ///   让权重自带句柄后，所有调用点无需改动即可获得 GPU 加速。
    const GpuTensor* gpu = nullptr;

    [[nodiscard]] bool valid() const noexcept {
        return data != nullptr && n_in > 0 && n_out > 0;
    }

    /// 单行字节数
    [[nodiscard]] int64_t row_bytes() const;

    /// 整张量字节数
    [[nodiscard]] int64_t total_bytes() const;
};

/// 从 TensorRef 构造。
///
/// 支持 2 维与 3 维（3 维时把前两维当矩阵，第三维另行处理）。
/// `expert` >= 0 时取 3 维张量的第 expert 片。
bool make_weight(const GgufLoader& loader, const TensorRef& t,
                 QuantWeight* out, int32_t expert = -1);

/// 按名字取权重，找不到返回 false
bool weight_by_name(const GgufLoader& loader, const std::string& name,
                    QuantWeight* out, int32_t expert = -1);

/// y = W * x，W 是量化权重。
///
/// 逐行反量化后点积。这是正确性基准，不是生产路径
/// （生产路径是 CUDA 的融合 kernel）。
/// scratch 是行缓冲，长度至少 n_in。
bool matvec_quant(const QuantWeight& w, const float* x, float* y,
                  std::vector<float>* scratch);

/// 逐行反量化的便捷接口：把整行 o 解到 dst（长度 n_in）
bool dequant_row(const QuantWeight& w, int64_t o, float* dst);

/// 嵌入查表：token_embd 形状 (dim, vocab)，取第 id 列。
///
/// 因为 dims[0]=dim 变化最快，第 id 列就是数据里连续的 dim 个值：
///   offset = id * row_bytes(dim)
/// 所以直接按「一行 dim 个权重」反量化即可。
bool embedding_lookup(const QuantWeight& emb, int32_t token_id, float* out,
                      std::vector<float>* scratch);

/// LM head：对给定 hidden 计算全部 vocab 的 logits。
///
/// 129280 行 × 5120 输入，逐行点积约 6.6 亿次乘加。
/// CPU 上很慢（约 1-2 秒），但正确。
bool lm_head(const QuantWeight& head_w, const float* hidden, float* logits,
             std::vector<float>* scratch);

/// 只算指定 token 子集的 logits（采样时通常只需要 top-k 候选）
bool lm_head_subset(const QuantWeight& head_w, const float* hidden,
                    const int32_t* ids, int32_t n_ids, float* logits,
                    std::vector<float>* scratch);

}  // namespace dsv41
