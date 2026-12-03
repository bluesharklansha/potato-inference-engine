// ============================================================================
// csa2_compress.hpp —— CSA2 压缩 KV 路径
//
// 官方 model.py 的 Compressor + Indexer。这一层是 CSA2 的核心：
// 滑窗只给 128 token 的近距上下文，长距上下文靠压缩 latent。
//
// 数据流（ratio > 0 的层）：
//
//   1. Compressor（仅 kv_source 层）
//        kv_lat = norm(池化)
//        池化方式：ratio=1 时直接投影；ratio>1 时组内 softmax 加权池化
//        **返回的是 RoPE 之前的 latent**，因为 indexer 要未旋转形式
//
//   2. Indexer（仅 index_source 层）
//        index_k = norm(wk(latent))，加 RoPE，量化
//        q_idx = wq_b(qr)，加 RoPE
//        score = relu(dot(q_idx, index_k)) * weights_proj(x)
//        → 两级 top-k → 选出要看的压缩位置
//
//   3. 压缩 latent 加 RoPE 后写入 compress_kv_cache
//
//   4. 注意力把滑窗 KV 与压缩 KV 拼接，用 indexer 给的索引做 sparse attn
//
// 张量名（实测 blk.20）：
//   attn_compressor_kv.weight   (5120, 512)    BF16
//   attn_compressor_norm.weight (512,)         F32
//   indexer.attn_k.weight       (512, 128)     BF16
//   indexer.attn_q_b.weight     (1280, 4096)   BF16   32 头 x 128
//   indexer.k_norm.weight       (128,)         F32
//   indexer.proj.weight         (5120, 32)     BF16   32 头的权重
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "ops.hpp"

namespace dsv41 {

/// 一层压缩路径的权重
struct CompressWeights {
    // Compressor
    QuantWeight compressor_kv;     // dim -> head_dim (512)
    /// wgate：组内 softmax 池化的门控（官方 Compressor.wgate）
    ///
    /// 只在该层 compress_ratio > 1 时存在（官方的 ratio==1 走纯投影，
    /// 不需要 gate）。GGUF 里叫 attn_compressor_gate.weight。
    QuantWeight compressor_gate;   // dim -> head_dim (512)
    std::vector<float> compressor_norm;   // head_dim

    // Indexer
    QuantWeight indexer_attn_k;    // head_dim -> index_head_dim (128)
    QuantWeight indexer_attn_q_b;  // q_lora_rank -> n_idx_heads*index_head_dim
    QuantWeight indexer_proj;      // dim -> n_idx_heads
    std::vector<float> indexer_k_norm;    // index_head_dim

    [[nodiscard]] bool compressor_valid() const noexcept {
        return compressor_kv.valid() && !compressor_norm.empty();
    }
    [[nodiscard]] bool indexer_valid() const noexcept {
        return indexer_attn_k.valid() && indexer_attn_q_b.valid() &&
               indexer_proj.valid() && !indexer_k_norm.empty();
    }
};

/// 载入一层的压缩/索引权重。
///
/// 若该层不是 kv_source / index_source，对应部分留空且不报错。
bool load_compress_weights(const GgufLoader& loader, int32_t layer_id,
                           bool want_compressor, bool want_indexer,
                           CompressWeights* out, std::string* error = nullptr);

/// 压缩参数
struct CompressParams {
    int32_t dim = 5120;
    int32_t head_dim = 512;
    int32_t rope_head_dim = 64;
    int32_t q_lora_rank = 1280;

    int32_t compress_ratio = 2;
    int32_t index_n_heads = 32;
    int32_t index_head_dim = 128;
    int32_t index_topk = 512;

    int32_t candidate_topk_blocks = 2048;
    int32_t candidate_block_size = 8;

    float compress_rope_theta = 160000.0f;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-20f;
    float softmax_scale_index = 0.0f;   // 0 表示用 index_head_dim^-0.5

    // 每个 query 能看到多少个压缩位置（decode 时就是 end_pos // ratio）
    int64_t compress_len = 0;
};

/// Compressor 的工作区
struct CompressWorkspace {
    std::vector<float> kv_proj;      // head_dim
    std::vector<float> gate_proj;    // head_dim
    // 部分组的暂存（decode 时一组可能还没填满）
    std::vector<float> kv_state;     // ratio * head_dim
    std::vector<float> score_state;  // ratio * head_dim
    std::vector<float> latent;       // head_dim
    std::vector<float> row_buf;
    int32_t filled = 0;              // 当前组已填几个

    void reserve(const CompressParams& p);
};

/// 单个 token 的 compressor 前向。
///
/// x:     输入，长度 dim
/// pos:   当前 token 位置
/// out:   输出 latent，长度 head_dim
/// 返回 true 表示本步产出了完整的 latent（即 (pos+1) % ratio == 0）。
///
/// ratio == 1 时每步都产出（纯投影，无池化）。
bool compressor_step(const CompressWeights& w, const CompressParams& p,
                     const float* x, int64_t pos, CompressWorkspace* ws,
                     float* out, std::string* error = nullptr);

/// Indexer 的工作区
struct IndexWorkspace {
    std::vector<float> q_idx;        // n_idx_heads * index_head_dim
    std::vector<float> k_idx;        // index_head_dim
    std::vector<float> weights;      // n_idx_heads
    std::vector<float> scores;       // n_positions
    std::vector<float> row_buf;
    std::vector<int32_t> topk;       // 结果
    int32_t topk_width = 0;

    void reserve(const CompressParams& p, int64_t max_positions);
};

/// 计算 indexer 对各个压缩位置的分数。
///
/// qr:        q_lora 的输出（未拆头），长度 q_lora_rank
/// x:         原始 hidden，用于 weights_proj
/// index_k:   已写入的 index key 表，[n_positions, index_head_dim]
/// pos:       当前位置
/// scores:    输出，长度 n_positions
bool indexer_scores_layer(const CompressWeights& w, const CompressParams& p,
                          const float* qr, const float* x,
                          const float* index_k, int32_t n_positions,
                          int64_t pos, IndexWorkspace* ws, float* scores,
                          std::string* error = nullptr);

/// 把压缩 latent 加 RoPE 后写入 KV 缓存
bool write_compress_latent(LayerKvCache* cache, const float* latent,
                           int32_t head_dim, int32_t rope_head_dim,
                           int64_t group_index, int64_t rope_pos,
                           float theta, bool fp4_after_rope = false);

/// 把 index key 加 RoPE 后写入（供下次检索）
bool write_index_key(IndexWorkspace* ws, float* index_k_table,
                     int32_t n_positions, int32_t index_head_dim,
                     int32_t rope_head_dim, int64_t group_index,
                     int64_t rope_pos, float theta);

}  // namespace dsv41
