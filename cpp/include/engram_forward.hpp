// ============================================================================
// engram_forward.hpp —— Engram 前向：把 n-gram 查表写进残差流
//
// 严格对齐官方 model.py 的 Engram.forward（第 350-370 行）：
//
//   kv    = wkv(embed(hash_ids).flatten(-2))
//   key, value = kv.split([hc_mult*dim, dim], dim=-1)
//   key   = key.unflatten(-1, (hc_mult, dim))
//   weight = q_weight * k_weight                      ← 只以乘积形式使用
//
//   rstd  = rsqrt(mean(x^2, -1) + eps) * rsqrt(mean(key^2, -1) + eps)
//   dot   = Σ_d (x[d] * weight[d] * key[d]) * rstd * dim^-0.5
//   gate  = sigmoid( copysign(sqrt(|dot|.clamp_min(clamp_value)), dot) )
//   out   = x + gate * value                          ← gate 逐 (token, hc 副本)
//
// 三个容易出错的细节：
//
//   1. **归一化是按 (token, hc 副本) 分别做的，不是跨副本联合**。
//      rstd 里两个 mean 都沿最后一维 dim。写成跨副本归一化会全错。
//
//   2. **gate 前有带符号平方根**：copysign(sqrt(|dot|), dot)。
//      负的 dot 会得到负的 sqrt，再进 sigmoid => gate < 0.5。
//      直接 sigmoid(dot) 是错的。
//
//   3. `clamp_min(clamp_value)` 里的 clamp 作用在 |dot| 上，
//      避免 sqrt(0) 的导数为无穷（推理时只影响数值，不影响梯度）。
//
// 权重来源：
//   per_layer_token_embd.weight   (256, 768022850) IQ4_NL   engram 表（103 GiB，在 part5）
//   blk.N.engram.wkv.weight       (n_hash_cols*256, dim*(hc_mult+1))
//   blk.N.engram.q_weight         (hc_mult, dim)
//   blk.N.engram.k_weight         (hc_mult, dim)
//
// 表本身走 EngramCache（行粒度 LRU），其余权重是普通 Linear。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

namespace dsv41 {

/// 一层 engram 的权重
struct EngramWeights {
    int32_t layer_id = -1;

    /// wkv: (n_hash_cols*head_dim) -> dim*(hc_mult+1)
    QuantWeight wkv;

    /// engram_gate: dim x hc_mult（实测 (5120,4) F32）。
    /// 官方是两个张量 q_weight / k_weight 且只以乘积形式使用，
    /// GGUF 已把它们折叠成一个。
    std::vector<float> gate;

    /// q_weight / k_weight，形状 [hc_mult, dim]（平铺）
    std::vector<float> q_weight;
    std::vector<float> k_weight;

    [[nodiscard]] bool valid() const noexcept {
        return wkv.valid() && !gate.empty();
    }
};

/// 载入一层的 engram 权重。
///
/// 若该层没有 engram 张量，返回 false 且 error 留空（不是错误，只是没有）。
bool load_engram_weights(const GgufLoader& loader, int32_t layer_id,
                         EngramWeights* out, std::string* error = nullptr,
                         GpuWeightStore* store = nullptr);

/// engram 运行参数
struct EngramParams {
    int32_t dim = 5120;
    int32_t hc_mult = 4;
    int32_t ngram_size = 4;
    int32_t n_heads = 8;
    int32_t head_dim = 256;
    float norm_eps = 1e-20f;
    float clamp_value = 1e-6f;

    /// 注入强度系数（乘以 gate）。默认 1.0 = 正常注入。
    ///
    /// 曾经默认 0（关闭），理由是「GGUF 的 engram_gate 四列量级差异达 50 倍、
    /// 中位数低到 1e-10，与官方 q_weight * k_weight 语义不符」。
    ///
    /// 这个顾虑已被参照引擎的文档否定。见
    /// ref-engine/deepseek-v4.1-flash-1017-gguf-ktransformers/docs/gguf.md：
    ///   "The F32 gate is split back at load into a bf16 pair whose product is
    ///    exactly the gate. The gate is a product of two bf16 values, so its
    ///    significand is a product of two integers below 256, and any such pair
    ///    of factors serves."
    ///   "With the hot slots held fixed, the two layouts give the same NLL on
    ///    all 11,496 tokens."
    ///
    /// 即：量级差异大是「两个 bf16 之积」的正常特征，两种布局数值等价。
    ///
    /// 官方 model.py:350-365 的 Engram.forward 是无条件注入：
    ///   return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2))
    /// gate 由 sigmoid(带符号 sqrt(dot)) 给出，在 0..1 之间，不需额外缩放。
    ///
    /// 所以正确做法是 1.0，不是 0。
    float inject_scale = 1.0f;

    [[nodiscard]] int32_t n_hash_cols() const noexcept {
        return (ngram_size - 1) * n_heads;
    }
    /// wkv 的输入维度
    [[nodiscard]] int32_t wkv_in() const noexcept {
        return n_hash_cols() * head_dim;
    }
    /// wkv 的输出维度
    [[nodiscard]] int32_t wkv_out() const noexcept {
        return dim * (hc_mult + 1);
    }
};

/// engram 前向的工作区
struct EngramWorkspace {
    /// n_hash_cols 行反量化后的嵌入，[n_hash_cols, head_dim]
    std::vector<float> embed_buf;
    /// wkv 输出，[dim*(hc_mult+1)]
    std::vector<float> kv;
    /// wkv 输入（展平后的嵌入），[n_hash_cols*head_dim]
    std::vector<float> flat_embed;
    std::vector<float> row_buf;
    std::vector<int64_t> hash_ids;
    std::vector<int32_t> q_tokens;

    void reserve(const EngramParams& p);
};

/// 对单个位置执行 engram 注入。
///
/// stream:   输入输出，[hc_mult, dim] 平铺，原地更新
/// hasher:   哈希器（提供 token_map 与 hash_at）
/// cache:    engram 行缓存（可为 nullptr，此时跳过注入）
/// tokens:   已见 token 的压缩 id 序列（长度 >= pos+1）
/// pos:      当前位置
///
/// 返回 true 表示执行了注入；false 表示该层无 engram 或 cache 不可用（不是错误）。
bool engram_inject_token(const EngramWeights& w, const EngramParams& p,
                         float* stream, const EngramHasher& hasher,
                         EngramCache* cache, const int32_t* tokens, int64_t pos,
                         EngramWorkspace* ws, std::string* error = nullptr);

}  // namespace dsv41
