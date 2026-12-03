// ============================================================================
// attention_forward.hpp —— 单层注意力的完整前向
//
// 严格对齐官方 model.py 的 Attention.forward（行 766-793）：
//
//   qr = q_norm(wq_a(x))                       5120 -> 1280
//   q  = wq_b(qr).view(64, 512)                1280 -> 32768
//   RoPE(q[..., -64:])
//
//   kv = kv_norm(wkv(x))                       5120 -> 512   ★ 单头
//   RoPE(kv[..., -64:])
//   fp8 量化（本实现改用 fp32/int8/int4，见 kv_cache.hpp）
//
//   [若 ratio > 0] compressor 池化 + indexer 选稀疏位置
//   o = sparse_attn(q, kv, attn_sink, topk_idxs, 512^-0.5)
//   RoPE_inverse(o[..., -64:])
//
//   o = o.view(8, 4096)                        8 组 x (8 头 x 512)
//   o = einsum("gd,grd->gr", o, wo_a)          每组 4096 -> 1024
//   x = wo_b(o.flatten())                      8192 -> 5120
//
// 关键点：
//   1. **KV 是单头**（num_key_value_heads=1），64 个 query 头共享同一个 KV
//   2. `attn_output_a` 是 8 个独立的 (512→1024) 矩阵平铺，
//      不是一个 4096→8192 的大矩阵。必须按组分块调用 matvec。
//   3. RoPE 只在最后 64 维（qk_rope_head_dim）上，前面 448 维是 nope
//   4. 输出也做一次逆 RoPE（官方 apply_rotary_emb(..., inverse=True)）
// ============================================================================
#pragma once

#include <string>
#include <vector>

#include "csa2.hpp"
#include "csa2_compress.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "ops.hpp"

namespace dsv41 {

/// 一层注意力的权重集合
struct AttnWeights {
    QuantWeight wq_a;      // 5120 -> 1280
    QuantWeight wq_b;      // 1280 -> 32768
    QuantWeight wkv;       // 5120 -> 512
    QuantWeight wo_a;      // 4096 -> 8192（8 组块对角）

    /// wo_a 的 8 个 GPU 子视图（每组 1024 行 x 4096 元素）。
    ///
    /// 不能直接用 wo_a 的整张量 GPU 视图：它是块对角的，
    /// 每组只能乘自己那 4096 维的输入。这里为每组各建一个视图，
    /// 它们共享同一次 cudaMalloc，只是偏移不同。
    const GpuTensor* wo_a_groups[8] = {nullptr};
    /// 注意：视图的实际存储由 GpuWeightStore::hold_slice_views 持有。
    /// 这里**不能**放 std::vector<GpuTensor>：AttnWeights 会被按值拷贝，
    /// vector 重分配会让 wo_a_groups 悬空（之前踩过这个坑）。
    QuantWeight wo_b;      // 8192 -> 5120

    // norm 权重（F32，一维）
    std::vector<float> q_norm;      // 1280
    std::vector<float> kv_norm;     // 512
    std::vector<float> attn_sink;   // 64（每头一个）

    [[nodiscard]] bool valid() const noexcept {
        return wq_a.valid() && wq_b.valid() && wkv.valid() &&
               wo_a.valid() && wo_b.valid() &&
               !q_norm.empty() && !kv_norm.empty() && !attn_sink.empty();
    }
};

/// 从 GGUF 载入一层的注意力权重
///
/// store 非空时，能常驻显存的权重会被上传并挂上 gpu 句柄；
/// 之后 matvec_quant 会自动走 GPU。
bool load_attn_weights(const GgufLoader& loader, int32_t layer_id,
                       AttnWeights* out, std::string* error = nullptr,
                       GpuWeightStore* store = nullptr);

/// 注意力前向的可选压缩路径状态。
///
/// ratio > 0 的层需要它；纯滑窗层（ratio=0）传 nullptr。
struct AttnCompressState {
    /// 压缩与索引权重（该层是否真有由 valid() 决定）
    const CompressWeights* compress_weights = nullptr;
    /// 该层的工作区
    CompressWorkspace* compress_ws = nullptr;
    IndexWorkspace* index_ws = nullptr;

    /// index key 表（跨步持久），[max_positions, index_head_dim]
    float* index_k_table = nullptr;
    int32_t index_k_positions = 0;
    int32_t index_head_dim = 0;

    /// 是否本层是 kv_source / index_source
    bool is_kv_source = false;
    bool is_index_source = false;

    /// 上层发布的 topk（非 index_source 层复用）
    const std::vector<int32_t>* shared_topk = nullptr;
    int32_t shared_topk_width = 0;

    /// 本层产出（供后续层复用）
    std::vector<int32_t> out_topk;
    int32_t out_topk_width = 0;
};

/// 一层注意力的运行参数
struct AttnParams {
    int32_t n_heads = 64;
    int32_t head_dim = 512;
    int32_t rope_head_dim = 64;
    int32_t q_lora_rank = 1280;
    int32_t o_lora_rank = 1024;
    int32_t o_groups = 8;
    int32_t window_size = 128;
    int32_t compress_ratio = 0;
    int32_t index_topk = 512;

    // RoPE
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    int64_t original_seq_len = 65536;

    float norm_eps = 1e-20f;

    /// 当前层号（由 Transformer 填入，仅用于诊断/调试的 dump 文件名）。
    int32_t layer_id = -1;

    /// index_k_table 的来源（跨层共享）。
    ///
    /// 官方 SGLang 用静态映射 source_layer_of：
    ///   own_k 层（有 indexer.attn_k 的 2/8/14/20）用自己的表
    ///   读层（只有 indexer.attn_q_b + proj 的 24/28/32/36）读 layer 20 的表
    ///
    /// 参照引擎 docs/1017-changes.md：
    ///   "The SGLang port maps each layer to its source layer statically,
    ///    so it never had this bug and needs no change."
    ///
    /// nullptr 表示用本层自己的表（own_k 层）。
    /// 由 Transformer 在 init 时填好。
    float* index_source_table = nullptr;
    /// 来源层号（仅用于诊断，-1 表示无 indexer）
    int32_t index_source_layer = -1;

    /// ---- 批量 prefill：预投影（可选）----
    ///
    /// 非空时 attn_forward_token **跳过** wq_a / wq_b / wkv 三个 GEMV，
    /// 直接用调用方算好的结果。三个投影合计 36.8 MB/层权重，
    /// 批量路径用 x-batched 内核把权重流量降为 1/n。
    /// pre_qr 要求已做过 q_norm；pre_kv 要求已做过 kv_norm。
    /// 单 token decode 路径保持 nullptr，行为完全不变。
    const float* pre_qr = nullptr;   // [q_lora_rank]
    const float* pre_q = nullptr;    // [n_heads * head_dim]
    const float* pre_kv = nullptr;   // [head_dim]

    [[nodiscard]] int32_t nope_head_dim() const noexcept {
        return head_dim - rope_head_dim;
    }
};

/// 注意力前向的工作区（避免每次分配）
struct AttnWorkspace {
    std::vector<float> qr;        // q_lora_rank
    std::vector<float> q;         // n_heads * head_dim
    std::vector<float> kv;        // head_dim
    std::vector<float> o;         // n_heads * head_dim
    std::vector<float> o_group;   // 每组的输出 o_lora_rank
    std::vector<float> o_cat;     // o_groups * o_lora_rank
    std::vector<float> x_out;     // dim
    std::vector<float> row_buf;   // 反量化行缓冲
    std::vector<float> kv_buffer;// 读出的 KV
    std::vector<int32_t> idxs;    // 稀疏索引

    // ---- 复用缓冲，避免每层动态分配 ----
    // 40 层 x 8 次分配 = 320 次/token，且 kv_table 要清零 256 KB
    std::vector<float> kv_table;    // 滑窗 KV + 压缩 latent
    std::vector<int32_t> all_idx;   // 拼起来的索引
    std::vector<float> score_buf;   // indexer 打分
    std::vector<int32_t> topk_buf;  // topk 结果
    std::vector<float> lat_buf;     // 压缩器输出的 latent
    // 下面两块不能和上面共用：
    //   lat_buf2  read_compress 的临时，和 lat_buf 是两个不同阶段的输入，
    //             共用会互相覆盖（曾经导致 logits 从 13.34 变 18.74）
    //   kn_buf    indexer 的 k 临时，和 score_buf 分开更安全
    std::vector<float> lat_buf2;
    std::vector<float> kn_buf;

    // ---- 诊断专用（仅 DSV41_DUMP_ATTN 时需要）----
    //
    // q 和 kv 都是**原地**加 RoPE 的，所以 RoPE 之前的原始值拿不到。
    // 这两块在 RoPE 之前拷贝一份，供离线二分定位用。
    // 平时为空（不分配，零开销）；dump 开关打开时才 reserve。
    std::vector<float> q_full;   // n_heads * head_dim，RoPE 之前
    std::vector<float> kv_full;  // head_dim，RoPE 之前

    void reserve(const AttnParams& p, int32_t dim);
};

/// 单 token 的注意力前向（用于 decode 阶段）。
///
/// x:            输入，长度 dim
/// pos:          当前 token 位置
/// cache:        该层的 KV 缓存（滑窗 + 压缩）
/// out:          输出，长度 dim
///
/// 只处理「一个 token」的情形，这是 decode 的主路径。
/// prefill 需要一次处理多个 token，此处不实现（留待后续）。
bool attn_forward_token(const AttnWeights& w, const AttnParams& p,
                        const float* x, int64_t pos, LayerKvCache* cache,
                        AttnWorkspace* ws, float* out,
                        std::string* error = nullptr,
                        AttnCompressState* comp = nullptr);

}  // namespace dsv41