// ============================================================================
// csa2_compress.cpp
// ============================================================================
#include "csa2_compress.hpp"

#include "act_quant_fp4.hpp"
#include "rope_freq.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dsv41 {

namespace {

/// 对向量尾部 rot_dim 维施加 RoPE（与 attention_forward 里的一致）
void rope_tail(float* v, int32_t total, int32_t rot_dim, int64_t pos,
               float theta, bool inverse) {
    if (rot_dim <= 0 || rot_dim > total) return;
    const int32_t offset = total - rot_dim;
    const int32_t half = rot_dim / 2;
    float* r = v + offset;
    for (int32_t i = 0; i < half; ++i) {
        // compress_ratio>0 的层用 theta=160000 + YaRN(65536, factor=16)
        // （官方 precompute_freqs_cis 的 original_seq_len 分支）。
        const int64_t yarn_orig = (theta > 10000.0f) ? 65536 : 0;
        const float freq =
            rope_freq_yarn(i, rot_dim, theta, yarn_orig, /*factor=*/16.0f);
        const float ang = static_cast<float>(pos) * freq;
        const float c = std::cos(ang);
        const float s = inverse ? -std::sin(ang) : std::sin(ang);
        // 配对方式必须与官方一致：相邻配对 (x[2i], x[2i+1])，
        // 不是前后半配对。见 attention_forward.cpp 里 rope_tail 的说明。
        const float a = r[2 * i];
        const float b = r[2 * i + 1];
        r[2 * i] = a * c - b * s;
        r[2 * i + 1] = a * s + b * c;
    }
}

bool load_f32_vec(const GgufLoader& loader, const std::string& name,
                  std::vector<float>* dst) {
    QuantWeight t;
    if (!weight_by_name(loader, name, &t)) return false;
    const int64_t n = t.n_in * t.n_out;
    if (n <= 0) return false;
    dst->assign(static_cast<size_t>(n), 0.0f);
    return dequant_row(t, 0, dst->data());
}

}  // namespace

bool load_compress_weights(const GgufLoader& loader, int32_t layer_id,
                           bool want_compressor, bool want_indexer,
                           CompressWeights* out, std::string* error) {
    if (!out) return false;
    const std::string p = "blk." + std::to_string(layer_id) + ".";

    out->compressor_norm.clear();
    out->indexer_k_norm.clear();

    if (want_compressor) {
        if (!weight_by_name(loader, p + "attn_compressor_kv.weight",
                            &out->compressor_kv)) {
            if (error) *error = p + "缺少 attn_compressor_kv.weight";
            return false;
        }
        // wgate：组内 softmax 池化的门控。
        //
        // 官方 Compressor.__init__（model.py:447-448）：
        //   if compress_ratio > 1: self.wgate = Linear(args.dim, head_dim)
        // 即 ratio == 1 的层没有 wgate，ratio > 1 的层必须有。
        //
        // 之前这里漏了它，compressor_step 用 |kv| 当门控代替，
        // 导致压缩 KV 全错 —— 而层 2-39 的 attention 都依赖它。
        (void)weight_by_name(loader, p + "attn_compressor_gate.weight",
                             &out->compressor_gate);

        if (!load_f32_vec(loader, p + "attn_compressor_norm.weight",
                          &out->compressor_norm)) {
            if (error) *error = p + "缺少 attn_compressor_norm.weight";
            return false;
        }
    }

    if (want_indexer) {
        if (!weight_by_name(loader, p + "indexer.attn_k.weight",
                            &out->indexer_attn_k)) {
            if (error) *error = p + "缺少 indexer.attn_k.weight";
            return false;
        }
        if (!weight_by_name(loader, p + "indexer.attn_q_b.weight",
                            &out->indexer_attn_q_b)) {
            if (error) *error = p + "缺少 indexer.attn_q_b.weight";
            return false;
        }
        if (!weight_by_name(loader, p + "indexer.proj.weight",
                            &out->indexer_proj)) {
            if (error) *error = p + "缺少 indexer.proj.weight";
            return false;
        }
        if (!load_f32_vec(loader, p + "indexer.k_norm.weight",
                          &out->indexer_k_norm)) {
            if (error) *error = p + "缺少 indexer.k_norm.weight";
            return false;
        }
    }

    return true;
}

void CompressWorkspace::reserve(const CompressParams& p) {
    kv_proj.resize(static_cast<size_t>(p.head_dim));
    gate_proj.resize(static_cast<size_t>(p.head_dim));
    latent.resize(static_cast<size_t>(p.head_dim));
    const int32_t r = (p.compress_ratio > 0) ? p.compress_ratio : 1;
    kv_state.resize(static_cast<size_t>(r) * p.head_dim);
    score_state.resize(static_cast<size_t>(r) * p.head_dim);
    row_buf.resize(static_cast<size_t>(std::max(p.dim, p.head_dim)));
}

bool compressor_step(const CompressWeights& w, const CompressParams& p,
                     const float* x, int64_t pos, CompressWorkspace* ws,
                     float* out, std::string* error) {
    if (!w.compressor_valid() || !x || !ws || !out) {
        if (error) *error = "compressor_step 参数无效";
        return false;
    }
    ws->reserve(p);

    const int32_t ratio = p.compress_ratio;
    if (ratio <= 0) {
        if (error) *error = "compress_ratio 必须 > 0";
        return false;
    }

    // 1. kv = wkv(x)
    if (!matvec_quant(w.compressor_kv, x, ws->kv_proj.data(), &ws->row_buf)) {
        if (error) *error = "compressor wkv 失败";
        return false;
    }

    // 1b. score = wgate(x)   （官方 model.py:465: kv, score = wkv(x), wgate(x)）
    //
    // 只有 ratio > 1 的层才有 wgate（官方 __init__ 里 if compress_ratio > 1 才建）。
    // 之前这里完全没做这一步，池化权重用 |kv| 顶替，压缩 KV 全错。
    bool have_gate = false;
    if (ratio > 1 && w.compressor_gate.valid()) {
        if (matvec_quant(w.compressor_gate, x, ws->gate_proj.data(),
                         &ws->row_buf)) {
            have_gate = true;
        }
    }

    if (ratio == 1) {
        // 纯投影：直接 norm 后返回
        rms_norm(ws->kv_proj.data(), w.compressor_norm.data(), out, p.head_dim,
                 p.norm_eps);
        return true;
    }

    // 2. ratio > 1：组内 softmax 加权池化
    //
    // 官方 model.py:476-482（decode 分支）：
    //   slot = start_pos % ratio
    //   self.kv_state[:bsz, slot]    = kv.squeeze(1)
    //   self.score_state[:bsz, slot] = score.squeeze(1)
    //   if (start_pos + 1) % ratio == 0:
    //       kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
    //
    // 注意 softmax 沿 ratio 维（组内），而每个 head_dim 位置独立。
    const int32_t slot = static_cast<int32_t>(pos % ratio);
    for (int32_t i = 0; i < p.head_dim; ++i) {
        ws->kv_state[static_cast<size_t>(slot) * p.head_dim +
                     static_cast<size_t>(i)] =
            ws->kv_proj[static_cast<size_t>(i)];
        // score 来自 wgate；缺 gate 时退回 0（softmax 后均匀），
        // 而不是之前用 |kv| 当门控的做法。
        ws->score_state[static_cast<size_t>(slot) * p.head_dim +
                        static_cast<size_t>(i)] =
            have_gate ? ws->gate_proj[static_cast<size_t>(i)] : 0.0f;
    }
    if (slot + 1 > ws->filled) ws->filled = slot + 1;

    const bool complete = ((pos + 1) % ratio == 0);
    if (!complete) return false;

    // 组已填满：对 score 沿 ratio 维做 softmax，再加权求和
    for (int32_t i = 0; i < p.head_dim; ++i) {
        float mx = -INFINITY;
        for (int32_t s = 0; s < ratio; ++s) {
            const float v =
                ws->score_state[static_cast<size_t>(s) * p.head_dim +
                                static_cast<size_t>(i)];
            if (v > mx) mx = v;
        }
        double sum = 0.0;
        for (int32_t s = 0; s < ratio; ++s) {
            const float v =
                ws->score_state[static_cast<size_t>(s) * p.head_dim +
                                static_cast<size_t>(i)];
            const float e = std::exp(v - mx);
            ws->score_state[static_cast<size_t>(s) * p.head_dim +
                            static_cast<size_t>(i)] = e;
            sum += e;
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        float acc = 0.0f;
        for (int32_t s = 0; s < ratio; ++s) {
            const float wgt =
                ws->score_state[static_cast<size_t>(s) * p.head_dim +
                                static_cast<size_t>(i)] * inv;
            acc += wgt * ws->kv_state[static_cast<size_t>(s) * p.head_dim +
                                      static_cast<size_t>(i)];
        }
        ws->latent[static_cast<size_t>(i)] = acc;
    }

    rms_norm(ws->latent.data(), w.compressor_norm.data(), out, p.head_dim,
             p.norm_eps);

    // 组已消费，重置
    ws->filled = 0;
    return true;
}

void IndexWorkspace::reserve(const CompressParams& p, int64_t max_positions) {
    q_idx.resize(static_cast<size_t>(p.index_n_heads) * p.index_head_dim);
    k_idx.resize(static_cast<size_t>(p.index_head_dim));
    weights.resize(static_cast<size_t>(p.index_n_heads));
    scores.resize(static_cast<size_t>(std::max<int64_t>(1, max_positions)));
    row_buf.resize(static_cast<size_t>(std::max(p.dim, p.q_lora_rank)));
    topk.assign(static_cast<size_t>(p.index_topk), -1);
    topk_width = 0;
}

bool indexer_scores_layer(const CompressWeights& w, const CompressParams& p,
                          const float* qr, const float* x,
                          const float* index_k, int32_t n_positions,
                          int64_t pos, IndexWorkspace* ws, float* scores,
                          std::string* error) {
    if (!w.indexer_valid() || !qr || !x || !ws || !scores) {
        if (error) *error = "indexer 参数无效";
        return false;
    }

    // 1. q_idx = wq_b(qr)，拆成 n_heads x head_dim
    if (!matvec_quant(w.indexer_attn_q_b, qr, ws->q_idx.data(),
                      &ws->row_buf)) {
        if (error) *error = "indexer wq_b 失败";
        return false;
    }
    // 2. 每个头加 RoPE（只在尾部 rope_head_dim）
    for (int32_t h = 0; h < p.index_n_heads; ++h) {
        float* qh = ws->q_idx.data() +
                    static_cast<int64_t>(h) * p.index_head_dim;
        // 官方 model.py:552：apply_rotary_emb(q[..., -rd:], self.freqs_cis[...])
        // 而 Indexer.freqs_cis 在 Attention.__init__ 里由
        //   compress_ratio > 0 -> compress_rope_theta(160000) + YaRN
        //   否则               -> rope_theta(10000)
        // 选定（model.py:681-697）。
        //
        // indexer 只在 index_source 层存在，而那些层的 compress_ratio 都 > 0，
        // 所以这里应该用 compress_rope_theta。原来固定用 rope_theta 是错的。
        const float idx_theta =
            (p.compress_ratio > 0) ? p.compress_rope_theta : p.rope_theta;
        rope_tail(qh, p.index_head_dim, p.rope_head_dim, pos, idx_theta,
                  false);

        // 官方 model.py:553：fp4_act_quant(q, fp4_block_size, True)
        // 在 RoPE 之后做，block 32，e8m0（2 的幂）scale。
        // 打分（model.py:557）是在量化后的 q 上做的，这是训练时的数值约定。
        if (std::getenv("DSV41_NO_ACTQ") == nullptr) {
            fp4_quant_dequant_inplace(qh, p.index_head_dim, /*block=*/32,
                                      /*e8m0_scale=*/true);
        }
    }

    // 3. weights = proj(x) * (softmax_scale * n_heads^-0.5)
    if (!matvec_quant(w.indexer_proj, x, ws->weights.data(), &ws->row_buf)) {
        if (error) *error = "indexer proj 失败";
        return false;
    }
    const float softmax_scale =
        (p.softmax_scale_index > 0.0f)
            ? p.softmax_scale_index
            : (1.0f / std::sqrt(static_cast<float>(p.index_head_dim)));
    const float wscale =
        softmax_scale / std::sqrt(static_cast<float>(p.index_n_heads));
    for (int32_t h = 0; h < p.index_n_heads; ++h) {
        ws->weights[static_cast<size_t>(h)] *= wscale;
    }

    // 4. score[t] = Σ_h relu(dot(q[h], k[t])) * weights[h]
    for (int32_t t = 0; t < n_positions; ++t) scores[t] = 0.0f;

    for (int32_t t = 0; t < n_positions; ++t) {
        const float* kt = index_k + static_cast<int64_t>(t) * p.index_head_dim;
        float acc = 0.0f;
        for (int32_t h = 0; h < p.index_n_heads; ++h) {
            const float* qh = ws->q_idx.data() +
                              static_cast<int64_t>(h) * p.index_head_dim;
            double dot = 0.0;
            for (int32_t d = 0; d < p.index_head_dim; ++d) {
                dot += static_cast<float>(qh[d]) * kt[d];
            }
            const float relu = (dot > 0.0) ? static_cast<float>(dot) : 0.0f;
            acc += relu * ws->weights[static_cast<size_t>(h)];
        }
        scores[t] = static_cast<float>(acc);
    }

    return true;
}

bool write_compress_latent(LayerKvCache* cache, const float* latent,
                           int32_t head_dim, int32_t rope_head_dim,
                           int64_t group_index, int64_t rope_pos,
                           float theta, bool fp4_after_rope) {
    if (!cache || !latent) return false;

    std::vector<float> tmp(static_cast<size_t>(head_dim));
    std::memcpy(tmp.data(), latent, static_cast<size_t>(head_dim) * sizeof(float));

    // RoPE 位置与缓存下标是两回事。
    //
    // 官方 model.py:754-761（写压缩缓存）：
    //   freqs = (self.freqs_cis[: seqlen - seqlen % ratio : ratio]
    //            if start_pos == 0
    //            else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
    //   apply_rotary_emb(latent[..., -rd:], freqs)
    //
    // decode（seqlen=1）时 RoPE 位置 = start_pos + 1 - ratio = pos + 1 - ratio。
    // 一个 latent 代表它所在组的**第一个** token，位置正是 pos+1-ratio。
    //
    // 原实现用 group_index = pos/ratio 当位置：
    //   pos=3, ratio=2: 官方 2，旧 1  -> 错
    //   pos=10, ratio=2: 官方 9，旧 5 -> 错
    // 这污染 38 层（ratio>0 的层）的全部压缩 KV。
    rope_tail(tmp.data(), head_dim, rope_head_dim, rope_pos, theta, false);

    // 官方 model.py:761 的顺序是 **先 RoPE 再 fp4_act_quant**；
    // 原实现是先 fp4 再 rope（注释还把官方顺序写反了），两者不等价。
    if (fp4_after_rope && std::getenv("DSV41_NO_ACTQ") == nullptr) {
        fp4_quant_dequant_inplace(tmp.data(), head_dim, 16);
    }

    return cache->write_compress(group_index, tmp.data());
}

bool write_index_key(IndexWorkspace* ws, float* index_k_table,
                     int32_t n_positions, int32_t index_head_dim,
                     int32_t rope_head_dim, int64_t group_index,
                     int64_t rope_pos, float theta) {
    if (!ws || !index_k_table) return false;
    if (group_index < 0 || group_index >= n_positions) return false;

    float* dst = index_k_table + group_index * index_head_dim;
    std::memcpy(dst, ws->k_idx.data(),
                static_cast<size_t>(index_head_dim) * sizeof(float));
    // RoPE 位置用 rope_pos（= pos+1-ratio），不是缓存下标 group_index。
    // 与 write_compress_latent 同理，见那边的注释和官方 model.py:539-545。
    rope_tail(dst, index_head_dim, rope_head_dim, rope_pos, theta, false);

    // 官方 model.py:546：fp4_act_quant(k, fp4_block_size, True)
    // 在 RoPE 之后做，block 32，e8m0 scale。
    // 顺序与官方一致：k_norm -> RoPE -> fp4 -> 写缓存。
    if (std::getenv("DSV41_NO_ACTQ") == nullptr) {
        fp4_quant_dequant_inplace(dst, index_head_dim, /*block=*/32,
                                  /*e8m0_scale=*/true);
    }
    return true;
}

}  // namespace dsv41
