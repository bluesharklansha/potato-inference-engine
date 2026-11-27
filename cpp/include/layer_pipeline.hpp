// ============================================================================
// layer_pipeline.hpp —— 40 层前向的调度骨架
//
// ★ 重要更正 ★
//
// 模型卡说 "Causal Encoder-Decoder (CED): 20-layer causal encoder followed by
// 20-layer decoder"，我一开始按字面理解成「两层堆栈、解码器 KV 从编码器投影」。
// **读了官方 model.py 后确认：代码里没有这种显式分层。**
//
// Transformer.forward 的真实流程：
//
//   h = embed(input_ids)                        # [b, s, dim]
//   h = h.unsqueeze(2).repeat(1,1,hc_mult,1)    # [b, s, hc_mult, dim]  扩成 4 条
//   pre_mix = make_identity_pre_mix(h, hc_mult)
//   for i, layer in enumerate(self.layers):     # 40 个平铺 Block，无编码器/解码器之分
//       if layer.engram: h = layer.engram(h, hashes, mask)
//       if i in target_layer_ids: main_hiddens.append(h.mean(dim=2))
//       h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
//   h = layer.hc_pre(h, pre_mix)                # 折叠回单条
//   logits = head(norm(h))
//
// 「编码器/解码器」的实际机制是 **CSA2 的层间共享**，不是两层堆栈：
//
//   SharedAttentionRuntime 只存四个槽位，源层写、消费层读：
//     compress_kv   <- kv_source_layers    = [2, 8, 14, 20]
//     index_k       <- kv_source_layers    （同上）
//     topk_idxs     <- index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]
//     candidates    <- candidate_source_layer = 20
//
// 所以 2/8/14/20 这些「源层」生产压缩 KV 与索引，其余层复用，
// 这才是「解码器不需要每层自己算 KV」的真实实现。
//
// 本文件负责的就是这个调度：按层顺序跑，维护共享槽位，处理 engram 与 MTP 抽头。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

#include "csa2.hpp"

namespace dsv41 {

/// 层间共享状态的四个槽位。
///
/// 官方注释：Layers run in order and every source writes before its consumers read,
/// so one slot each is enough and nothing needs resetting between forwards.
struct SharedAttnState {
    /// 压缩 KV（由 kv_source_layers 生产）
    float* compress_kv = nullptr;
    int32_t compress_kv_len = 0;

    /// index 键（由 kv_source_layers 生产）
    float* index_k = nullptr;
    int32_t index_k_len = 0;

    /// 稀疏 top-k 索引（由 index_source_layers 生产）
    std::vector<int32_t> topk_idxs;
    int32_t topk_width = 0;

    /// 候选块掩码（由 candidate_source_layer 生产）
    std::vector<uint8_t> candidates;
    int32_t candidates_width = 0;

    void clear() {
        compress_kv = nullptr;
        compress_kv_len = 0;
        index_k = nullptr;
        index_k_len = 0;
        topk_idxs.clear();
        topk_width = 0;
        candidates.clear();
        candidates_width = 0;
    }
};

/// 一层的静态角色，决定它在流水线里做什么
struct LayerRole {
    int32_t layer_id = 0;
    bool has_engram = false;        // layer_id in engram_layer_ids
    bool is_kv_source = false;      // layer_id in kv_source_layers
    bool is_index_source = false;   // layer_id in index_source_layers
    bool is_candidate_source = false; // layer_id == candidate_source_layer
    bool uses_candidates = false;   // candidate_source_layer >= 0 且 < layer_id
    bool is_mtp_target = false;     // layer_id in dspark_target_layer_ids
    int32_t compress_ratio = 0;     // compress_ratios[layer_id]
};

/// 从 config 推导每层角色。
///
/// 参数全部来自 inference/config.json：
///   kv_source_layers       = [2, 8, 14, 20]
///   index_source_layers    = [2, 8, 14, 20, 24, 28, 32, 36]
///   candidate_source_layer = 20
///   engram_layer_ids       = [1, 14]
///   dspark_target_layer_ids= [37, 38, 39]
///   compress_ratios        = 43 项（末尾 3 项对应 MTP 层）
std::vector<LayerRole> build_layer_roles(
    int32_t n_layers,
    const int32_t* compress_ratios, int32_t n_ratios,
    const int32_t* kv_source_layers, int32_t n_kv_src,
    const int32_t* index_source_layers, int32_t n_idx_src,
    int32_t candidate_source_layer,
    const int32_t* engram_layers, int32_t n_engram,
    const int32_t* mtp_targets, int32_t n_mtp);

/// 一个位置的哈希行号，跨所有 engram 层拼接。
///
/// 官方：engram_hashes[:, :, layer.engram.layer_hash_index, :]
/// 即 shape 为 [b, s, n_engram_layers, n_hash_cols]
struct EngramHashBlock {
    std::vector<int64_t> values;   // n_engram_layers * n_hash_cols
    int32_t n_engram_layers = 0;
    int32_t n_hash_cols = 0;

    /// 取第 idx 个 engram 层的行号
    [[nodiscard]] const int64_t* for_layer(int32_t idx) const {
        return values.data() + static_cast<int64_t>(idx) * n_hash_cols;
    }
};

/// 恒等 pre_mix。
///
/// 官方 make_identity_pre_mix：第一层用的 pre_mix 是「平均折叠」，
/// 即每条副本权重 1/hc_mult。之后每层用上一层产出的 pre。
void make_identity_pre_mix(float* pre_mix, int32_t hc_mult);

}  // namespace dsv41
