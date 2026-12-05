// ============================================================================
// block_forward.hpp —— 单个 Block 的前向
//
// 严格对齐官方 model.py 的 Block.forward（行 970-997）：
//
//   residual = x
//   attn_pre, attn_post, attn_comb = hc_mixes(x, hc_attn_fn, hc_attn_scale, hc_attn_base)
//   x = hc_pre(x, pre_mix)            ← 用**上一层**传下来的 pre_mix
//   x = attn_norm(x)
//   x = attn(x, start_pos, ...)
//   x = hc_post(x, residual, attn_post, attn_comb)
//
//   residual = x
//   ffn_pre, ffn_post, ffn_comb = hc_mixes(x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)
//   x = hc_pre(x, attn_pre)           ← 用**本层 attention** 算出的 attn_pre
//   x = ffn_norm(x)
//   x = ffn(x, image_mask)
//   x = hc_post(x, residual, ffn_post, ffn_comb)
//   return x, ffn_pre                 ← ffn_pre 交给下一层
//
// ★ 时序陷阱（源码注释明确）：
//   attention 用上一层 FFN 产出的 pre，FFN 用本层 attention 产出的 pre。
//   返回的是 ffn_pre，供**下一层**的 attention 使用。
//
// 残差流的形状是 [hc_mult, dim]（hc_mult=4 条并行副本）。
// ============================================================================
#pragma once

#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "attention_forward.hpp"
#include "csa2_compress.hpp"
#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "mhc.hpp"
#include "moe_forward.hpp"

namespace dsv41 {

/// Block 前向的分段计时（诊断用）
///
/// 单线程推理，用全局累加器而不加锁。
/// 每次 forward_token 前调用 reset_block_profile() 清零。
struct BlockProfile {
    double mix_ms = 0;        // compute_mixes（mHC 系数）
    double sinkhorn_ms = 0;   // split_sinkhorn（20 次迭代）
    double hc_pre_ms = 0;     // hc_pre（4x5120 加权）
    double norm_ms = 0;       // rms_norm
    double attn_ms = 0;       // attn_forward（含 Q/KV 投影、CSA2）
    // attention 内部细分
    double attn_qr_ms = 0;    // wq_a + q_norm
    double attn_q_ms = 0;     // wq_b (1280 -> 32768)
    double attn_kv_ms = 0;    // wkv + kv_norm
    double attn_rope_ms = 0;  // RoPE
    double attn_write_ms = 0; // KV 缓存写入
    double attn_comp_ms = 0;  // compressor + indexer
    double attn_core_ms = 0;  // 注意力核心
    double attn_wo_ms = 0;    // wo_a (8 组) + wo_b
    double hc_post_ms = 0;    // hc_post
    double moe_ms = 0;        // moe_forward_token（含专家流）
    double moe_route_ms = 0;  // 里面：路由（gate matvec + noaux_tc）
    double moe_shared_ms = 0; // 里面：共享专家
    double moe_experts_ms = 0;// 里面：路由专家的 ExpertStream
    double moe_glue_ms = 0;   // 里面：其余（归约、切片）
    double engram_ms = 0;     // engram 注入（在 transformer 里另计）
    double head_ms = 0;       // LM head + output_norm
    double collapse_ms = 0;   // 最后的 hc_pre 折叠
    int64_t blocks = 0;

    void reset() { *this = BlockProfile{}; }

    [[nodiscard]] double rest_total() const {
        return mix_ms + sinkhorn_ms + hc_pre_ms + norm_ms + hc_post_ms;
    }
};

/// 全局分段计时器（单线程）
[[nodiscard]] BlockProfile& block_profile();



/// 一层的全部权重
struct BlockWeights {
    AttnWeights attn;
    MoeWeights ffn;

    /// CSA2 压缩/索引权重（仅 ratio > 0 的层有）
    CompressWeights compress;
    bool has_compressor = false;
    bool has_indexer = false;
    bool is_kv_source = false;
    bool is_index_source = false;
    int32_t compress_ratio = 0;


    // norm 权重（F32 一维）
    std::vector<float> attn_norm;   // dim
    std::vector<float> ffn_norm;    // dim

    // mHC 参数
    std::vector<float> hc_attn_fn;     // hc*dim * mix_size
    std::vector<float> hc_attn_base;   // mix_size
    std::vector<float> hc_attn_scale;  // 3
    std::vector<float> hc_ffn_fn;
    std::vector<float> hc_ffn_base;
    std::vector<float> hc_ffn_scale;

    [[nodiscard]] bool valid() const noexcept {
        return attn.valid() && ffn.valid() &&
               !attn_norm.empty() && !ffn_norm.empty() &&
               !hc_attn_fn.empty() && !hc_ffn_fn.empty();
    }
};

/// 载入一层的全部权重
bool load_block_weights(const GgufLoader& loader, int32_t layer_id,
                        BlockWeights* out, std::string* error = nullptr,
                        GpuWeightStore* store = nullptr);

/// Block 运行参数
struct BlockParams {
    int32_t dim = 5120;
    int32_t hc_mult = 4;
    int32_t sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float norm_eps = 1e-20f;

    AttnParams attn;
    MoeParams ffn;
};

/// Block 前向的工作区
struct BlockWorkspace {
    std::vector<float> stream;     // [hc_mult, dim]
    std::vector<float> residual;   // [hc_mult, dim]
    std::vector<float> sub_in;     // [dim]  折叠后的子层输入
    std::vector<float> sub_out;    // [dim]  子层输出
    std::vector<float> norm_out;   // [dim]
    std::vector<float> pre_buf;    // [hc_mult]

    MhcCoeffs attn_coeffs;
    MhcCoeffs ffn_coeffs;

    AttnWorkspace attn_ws;
    MoeWorkspace ffn_ws;

    // CSA2 压缩路径
    CompressWorkspace compress_ws;
    IndexWorkspace index_ws;
    std::vector<float> index_k_table;   // [max_positions, index_head_dim]
    int32_t index_k_positions = 0;
    int32_t index_head_dim = 128;
    std::vector<int32_t> shared_topk;
    int32_t shared_topk_width = 0;

    void reserve(const BlockParams& p, int64_t max_positions = 4096);
};

/// 单 token 的 Block 前向。
///
/// stream:      输入输出，[hc_mult, dim]，原地更新
/// pre_mix:     输入 [hc_mult]，上一层传来的 pre_mix
/// pre_mix_out: 输出 [hc_mult]，本层产出的 ffn_pre，交给下一层
/// pos:         当前 token 位置
/// cache:       本层的 KV 缓存
bool block_forward_token(const BlockWeights& w, const BlockParams& p,
                         float* stream, const float* pre_mix,
                         float* pre_mix_out, int64_t pos, LayerKvCache* cache,
                         BlockWorkspace* ws, std::string* error = nullptr);

/// 一段 block 前向的前半：到 ffn_norm 为止，MoE 留给批量路径。
/// 结束后 ws->norm_out 就是 MoE 的输入。
bool block_forward_pre_moe(const BlockWeights& w, const BlockParams& p,
                           float* stream, const float* pre_mix,
                           float* pre_mix_out, int64_t pos,
                           LayerKvCache* cache, BlockWorkspace* ws,
                           std::string* error = nullptr);

/// 把本层的压缩/索引状态接到工作区上（逐 token 与批量两条路径共用）
void make_attn_compress_state(const BlockWeights& w, const BlockParams& p,
                              BlockWorkspace* ws, AttnCompressState* cst);

/// attention 子层的**前半**：residual / mhc mixes / hc_pre / attn_norm。
///
/// 结束后 `ws->norm_out` 就是 attention 的输入（长度 dim）。
/// 批量 prefill 需要在「逐 token 算输入」与「批量算 attention」之间切开，
/// 所以把 pre_moe 拆成 in / out 两半；block_forward_pre_moe 仍是它们的组合，
/// 逐 token 路径的行为完全不变。
bool block_forward_attn_in(const BlockWeights& w, const BlockParams& p,
                           float* stream, const float* pre_mix,
                           BlockWorkspace* ws, std::string* error = nullptr);

/// attention 子层的**后半** + FFN 前半：hc_post(attn) → ffn mixes → ffn_norm。
///
/// 进来前 `ws->sub_out` 必须是 attention 的输出；结束后 `ws->norm_out`
/// 是 MoE 的输入。
bool block_forward_attn_out(const BlockWeights& w, const BlockParams& p,
                            float* stream, BlockWorkspace* ws,
                            std::string* error = nullptr);

/// 一段 block 前向的后半：消费 ws->sub_out（MoE 输出），完成 hc_post 与输出。
bool block_forward_post_moe(const BlockWeights& w, const BlockParams& p,
                            float* stream, const float* pre_mix,
                            float* pre_mix_out, int64_t pos,
                            LayerKvCache* cache, BlockWorkspace* ws,
                            std::string* error = nullptr);

}  // namespace dsv41
