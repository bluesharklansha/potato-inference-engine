// ============================================================================
// csa2.hpp —— Compressed Sparse Attention 2（CPU 参考实现）
//
// 完整对齐官方实现：
//   inference/model.py   Attention / Compressor / Indexer / select_candidate_blocks
//   inference/kernel.py  sparse_attn_kernel
//
// 结构（按层静态配置，来自 compress_ratios）：
//
//   ratio = 0  → 纯滑窗，不压缩，用 rope_theta=10000，不启用 YaRN
//   ratio = 2  → 每 2 token 池化成 1 个 latent
//   ratio = 1  → 每 token 一个 latent（纯投影不池化）
//
// 每层都有滑动窗口（window_size=128），KV 存在环形缓冲里。
//
// 稀疏索引是两级：
//   第一级 select_candidate_blocks —— 第 20 层（candidate_source_layer）选出
//       2048 个块（每块 8 token）作为候选池
//   第二级 Indexer —— 其余 index 层在自己的权重下只在池内打分
//
// 注意几个容易写错的地方：
//   1. attn_sink 加在 softmax 的**分母**上：sum_exp += exp(sink - max)
//   2. 无效索引（-1）用有限下界 -1e30，不用 -inf，否则 exp(-inf - (-inf)) = NaN
//   3. Compressor 返回的是 **RoPE 之前** 的 latent，因为 Indexer 需要未旋转形式
//   4. latent 代表其组的**第一个 token**，所以第 j 组的位置是 j * ratio
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

/// 一层注意力的静态配置
struct Csa2LayerConfig {
    int32_t layer_id = 0;
    int32_t window_size = 128;      // window_size
    int32_t compress_ratio = 0;     // compress_ratios[layer_id]
    int32_t head_dim = 512;         // head_dim
    int32_t rope_head_dim = 64;     // rope_head_dim
    int32_t n_heads = 64;           // n_heads
    int32_t index_topk = 512;       // index_topk
    bool    is_kv_source = false;   // layer_id in kv_source_layers
    bool    is_index_source = false;// layer_id in index_source_layers
    bool    is_candidate_source = false; // layer_id == candidate_source_layer
    bool    uses_candidates = false;     // candidate_source_layer >= 0 且 < layer_id

    [[nodiscard]] int32_t nope_head_dim() const noexcept {
        return head_dim - rope_head_dim;
    }
};

/// 全局的候选块与索引共享状态（对应官方的 SharedAttentionRuntime）
struct SharedAttnRuntime {
    // 候选块掩码：[n_queries, n_positions]，true 表示该位置在候选池内
    std::vector<uint8_t> candidates;
    int32_t candidates_width = 0;

    // index topk 结果：[n_queries, topk]，-1 表示无效
    std::vector<int32_t> topk_idxs;
    int32_t topk_width = 0;

    void clear() {
        candidates.clear();
        candidates_width = 0;
        topk_idxs.clear();
        topk_width = 0;
    }
};

/// sparse attention：按索引 gather，带 attn_sink 的 online softmax。
///
/// q:         [n_queries, n_heads, head_dim]
/// kv:        [n_kv, head_dim]      —— 关键：KV 是 **单头共享** 的（num_key_value_heads=1）
/// attn_sink: [n_heads]
/// topk_idxs: [n_queries, topk]，-1 表示跳过
/// out:       [n_queries, n_heads, head_dim]
///
/// 与 kernel.py:328-390 的对应：
///   - scores_max 初始化为 -1e30（有限值，不是 -inf）
///   - 有效索引参与累加，无效索引的分数置 -inf
///   - 最终 sum_exp += exp(attn_sink[h] - scores_max[h])
void sparse_attn(const float* q, const float* kv, const float* attn_sink,
                 const int32_t* topk_idxs, int32_t n_queries, int32_t n_kv,
                 int32_t n_heads, int32_t head_dim, int32_t topk,
                 float softmax_scale, float* out);

/// 计算滑动窗口的 KV 索引（对应 get_window_topk_idxs）。
///
/// 返回 [n_queries, width]，width = min(seqlen, window_size)。
/// -1 表示该槽位没有内容。
void window_topk_idxs(int32_t window_size, int32_t seqlen, int64_t start_pos,
                      std::vector<int32_t>* out, int32_t* out_width);

/// 第一级：按块选候选（对应 select_candidate_blocks）。
///
/// logits:          [n_queries, n_positions]
/// compress_lens:   [n_queries]，每个 query 能看到多少个压缩位置
/// 输出 mask:       [n_queries, n_positions]，1 表示保留
///
/// 规则：
///   - 每个块取块内最高分作为块分
///   - **最新那个未填满的块强制保留**（置 +inf），否则它会被更早的完整块压过
///   - 取分数最高的 topk_blocks 个块，展开回位置掩码
void select_candidate_blocks(const float* logits, const int32_t* compress_lens,
                             int32_t n_queries, int32_t n_positions,
                             int32_t topk_blocks, int32_t block_size,
                             std::vector<uint8_t>* mask);

/// 第二级：Indexer 打分（对应 Indexer.forward 的分数部分）。
///
/// q_index:   [n_queries, n_index_heads, index_head_dim]
/// k_index:   [n_positions, index_head_dim]
/// weights:   [n_queries, n_index_heads]，来自 weights_proj
/// softmax_scale: index_head_dim^-0.5
/// 输出 score: [n_queries, n_positions]
///
/// 公式：
///   score[h][t] = dot(q[h], k[t])
///   score[h][t] = relu(score[h][t]) * weights[h]
///   score[t]    = Σ_h score[h][t]
/// 注意 relu 在乘权重**之前**。
void indexer_scores(const float* q_index, const float* k_index,
                    const float* weights, int32_t n_queries, int32_t n_positions,
                    int32_t n_index_heads, int32_t index_head_dim,
                    float softmax_scale, float* out_scores);

/// 从 index score 里取 top-k 位置，按位置升序返回；不可达的位置填 -1。
///
/// 对应 Indexer.forward 末尾：
///   topk = min(index_topk, end_pos // ratio)
///   idxs = index_score.topk(topk, sorted=False).indices.sort()
///   return where(idxs < compress_lens, idxs + offset, -1)
void indexer_topk(const float* scores, int32_t n_queries, int32_t n_positions,
                  int32_t index_topk, int32_t compress_len, int32_t offset,
                  std::vector<int32_t>* out, int32_t* out_width);

}  // namespace dsv41
