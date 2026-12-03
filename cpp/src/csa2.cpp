// ============================================================================
// csa2.cpp
// ============================================================================
#include "csa2.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace dsv41 {

namespace {

/// kernel.py 用 -1e30 而不是 -inf 作为分数下界。
/// 原因（源码注释）：全 -1 的行会算出 exp(-inf - (-inf)) = NaN。
/// 用有限下界时这类行输出全零，与训练 kernel 的约定一致。
constexpr float kNegHuge = -1e30f;

}  // namespace

void sparse_attn(const float* q, const float* kv, const float* attn_sink,
                 const int32_t* topk_idxs, int32_t n_queries, int32_t n_kv,
                 int32_t n_heads, int32_t head_dim, int32_t topk,
                 float softmax_scale, float* out) {
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t o_stride = q_stride;

    for (int32_t m = 0; m < n_queries; ++m) {
        const float* qm = q + static_cast<int64_t>(m) * q_stride;
        float* om = out + static_cast<int64_t>(m) * o_stride;
        const int32_t* idx = topk_idxs + static_cast<int64_t>(m) * topk;

        // 每个头独立的 running max / sum
        std::vector<float> scores_max(static_cast<size_t>(n_heads), kNegHuge);
        std::vector<float> sum_exp(static_cast<size_t>(n_heads), 0.0f);

        // 输出累加器清零（对应 T.clear(acc_o)）
        for (int32_t h = 0; h < n_heads; ++h) {
            float* oh = om + static_cast<int64_t>(h) * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        }

        // ---- online softmax 主循环（逐 KV 位置，等价于 kernel 的分块）----
        for (int32_t t = 0; t < topk; ++t) {
            const int32_t kvi = idx[t];
            if (kvi < 0 || kvi >= n_kv) continue;   // -1 表示无内容

            const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;

            for (int32_t h = 0; h < n_heads; ++h) {
                const float* qh = qm + static_cast<int64_t>(h) * head_dim;

                // score = dot(q, k) * scale
                float acc = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    acc += static_cast<float>(qh[d]) * kvt[d];
                }
                const float s = static_cast<float>(acc) * softmax_scale;

                // ---- online 更新 ----
                // 新 max = max(旧 max, s)
                const float new_max = std::max(scores_max[static_cast<size_t>(h)], s);
                // 缩放因子 = exp(旧 max - 新 max)
                const float scale = std::exp(
                    scores_max[static_cast<size_t>(h)] - new_max);
                // 当前项权重
                const float w = std::exp(s - new_max);

                sum_exp[static_cast<size_t>(h)] =
                    sum_exp[static_cast<size_t>(h)] * scale + w;

                // 已有输出按 scale 缩放，再加上 w * kv
                float* oh = om + static_cast<int64_t>(h) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) {
                    oh[d] = oh[d] * scale + w * kvt[d];
                }

                scores_max[static_cast<size_t>(h)] = new_max;
            }
        }

        // ---- attn_sink 加进**分母**（kernel.py:382）----
        // for i in T.Parallel(h): sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])
        for (int32_t h = 0; h < n_heads; ++h) {
            const float sink = attn_sink ? attn_sink[h] : kNegHuge;
            sum_exp[static_cast<size_t>(h)] +=
                std::exp(sink - scores_max[static_cast<size_t>(h)]);
        }

        // ---- 归一化 ----
        for (int32_t h = 0; h < n_heads; ++h) {
            float* oh = om + static_cast<int64_t>(h) * head_dim;
            const float d = sum_exp[static_cast<size_t>(h)];
            if (d > 0.0f) {
                const float inv = 1.0f / d;
                for (int32_t dd = 0; dd < head_dim; ++dd) oh[dd] *= inv;
            } else {
                // 全无效索引 + 无 sink 支撑：输出全零（与训练 kernel 约定一致）
                for (int32_t dd = 0; dd < head_dim; ++dd) oh[dd] = 0.0f;
            }
        }
    }
}

void window_topk_idxs(int32_t window_size, int32_t seqlen, int64_t start_pos,
                      std::vector<int32_t>* out, int32_t* out_width) {
    if (!out || !out_width) return;

    if (start_pos == 0) {
        // ---- prefill：每个 query 一行，各自看到自己的因果窗口 ----
        const int32_t width = std::min(seqlen, window_size);
        *out_width = width;
        out->assign(static_cast<size_t>(seqlen) * width, -1);

        for (int32_t t = 0; t < seqlen; ++t) {
            int32_t* row = out->data() + static_cast<int64_t>(t) * width;
            // idxs = (t - window_size + 1).clamp(0) + arange(width)
            const int32_t base = std::max(0, t - window_size + 1);
            for (int32_t i = 0; i < width; ++i) {
                const int32_t v = base + i;
                row[i] = (v > t) ? -1 : v;
            }
        }
    } else {
        // ---- decode：单个 query 看整个环，从最旧的开始列 ----
        const int32_t width = window_size;
        *out_width = width;
        out->assign(static_cast<size_t>(width), -1);
        const int32_t oldest = static_cast<int32_t>(start_pos % window_size) + 1;
        int32_t w = 0;
        for (int32_t i = oldest; i < window_size; ++i) {
            (*out)[static_cast<size_t>(w++)] =
                (i > start_pos) ? -1 : i;
        }
        for (int32_t i = 0; i < oldest; ++i) {
            (*out)[static_cast<size_t>(w++)] = (i > start_pos) ? -1 : i;
        }
    }
}

void select_candidate_blocks(const float* logits, const int32_t* compress_lens,
                             int32_t n_queries, int32_t n_positions,
                             int32_t topk_blocks, int32_t block_size,
                             std::vector<uint8_t>* mask) {
    if (!mask || n_positions <= 0 || block_size <= 0) return;

    // 向上取整到整块数（对应 F.pad(..., value=-inf)）
    const int32_t num_blocks = (n_positions + block_size - 1) / block_size;
    mask->assign(static_cast<size_t>(n_queries) * n_positions, 0);

    std::vector<float> block_score(static_cast<size_t>(num_blocks), kNegHuge);
    std::vector<int32_t> order(static_cast<size_t>(num_blocks), 0);

    for (int32_t q = 0; q < n_queries; ++q) {
        const float* lg = logits + static_cast<int64_t>(q) * n_positions;

        // ---- 每块取块内最高分；尾部不足块的填 -inf ----
        std::fill(block_score.begin(), block_score.end(), kNegHuge);
        for (int32_t b = 0; b < num_blocks; ++b) {
            float mx = kNegHuge;
            const int32_t lo = b * block_size;
            const int32_t hi = std::min(n_positions, lo + block_size);
            for (int32_t p = lo; p < hi; ++p) mx = std::max(mx, lg[p]);
            block_score[static_cast<size_t>(b)] = mx;
        }

        // ---- 最新那个未填满的块强制保留 ----
        // 源码注释：它装着最近的 token，但可能被更早的完整块压过
        if (compress_lens) {
            const int32_t last = (compress_lens[q] - 1) / block_size;
            if (last >= 0 && last < num_blocks) {
                block_score[static_cast<size_t>(last)] =
                    std::numeric_limits<float>::infinity();
            }
        }

        // ---- 取 top-block，分数仍是 -inf 的丢弃（不可达）----
        std::iota(order.begin(), order.end(), int32_t{0});
        const int32_t take = std::min(topk_blocks, num_blocks);
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
                          [&](int32_t a, int32_t b) {
                              const float va = block_score[static_cast<size_t>(a)];
                              const float vb = block_score[static_cast<size_t>(b)];
                              if (va != vb) return va > vb;
                              return a < b;
                          });

        uint8_t* mrow = mask->data() + static_cast<int64_t>(q) * n_positions;
        for (int32_t i = 0; i < take; ++i) {
            const int32_t b = order[static_cast<size_t>(i)];
            // 分数为 -inf 表示不可达，不保留
            if (block_score[static_cast<size_t>(b)] == kNegHuge &&
                !(compress_lens && b == (compress_lens[q] - 1) / block_size)) {
                continue;
            }
            const int32_t lo = b * block_size;
            const int32_t hi = std::min(n_positions, lo + block_size);
            for (int32_t p = lo; p < hi; ++p) mrow[p] = 1;
        }
    }
}

void indexer_scores(const float* q_index, const float* k_index,
                    const float* weights, int32_t n_queries, int32_t n_positions,
                    int32_t n_index_heads, int32_t index_head_dim,
                    float /*softmax_scale*/, float* out_scores) {
    if (!q_index || !k_index || !weights || !out_scores) return;

    for (int32_t s = 0; s < n_queries; ++s) {
        const float* qs = q_index +
            static_cast<int64_t>(s) * n_index_heads * index_head_dim;
        const float* ws = weights + static_cast<int64_t>(s) * n_index_heads;
        float* oscore = out_scores + static_cast<int64_t>(s) * n_positions;

        for (int32_t t = 0; t < n_positions; ++t) oscore[t] = 0.0f;

        for (int32_t h = 0; h < n_index_heads; ++h) {
            const float* qh = qs + static_cast<int64_t>(h) * index_head_dim;
            const float wh = ws[h];
            for (int32_t t = 0; t < n_positions; ++t) {
                const float* kt = k_index + static_cast<int64_t>(t) * index_head_dim;
                float acc = 0.0f;
                for (int32_t d = 0; d < index_head_dim; ++d) {
                    acc += static_cast<float>(qh[d]) * kt[d];
                }
                // 源码：index_score = (index_score.relu_() * weights).sum(dim=2)
                // relu 在乘权重**之前**
                const float s0 = static_cast<float>(acc);
                const float relu = s0 > 0.0f ? s0 : 0.0f;
                oscore[t] += relu * wh;
            }
        }
    }
}

void indexer_topk(const float* scores, int32_t n_queries, int32_t n_positions,
                  int32_t index_topk, int32_t compress_len, int32_t offset,
                  std::vector<int32_t>* out, int32_t* out_width) {
    if (!out || !out_width) return;

    const int32_t take = std::min(index_topk, n_positions);
    *out_width = take;
    out->assign(static_cast<size_t>(n_queries) * take, -1);

    std::vector<int32_t> order(static_cast<size_t>(n_positions), 0);

    for (int32_t q = 0; q < n_queries; ++q) {
        const float* sc = scores + static_cast<int64_t>(q) * n_positions;

        std::iota(order.begin(), order.end(), int32_t{0});
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (sc[a] != sc[b]) return sc[a] > sc[b];
                              return a < b;
                          });

        // 再按位置升序（源码 .sort(dim=-1)）
        std::vector<int32_t> picked(order.begin(), order.begin() + take);
        std::sort(picked.begin(), picked.end());

        int32_t* row = out->data() + static_cast<int64_t>(q) * take;
        for (int32_t i = 0; i < take; ++i) {
            const int32_t p = picked[static_cast<size_t>(i)];
            // where(idxs < compress_lens, idxs + offset, -1)
            row[i] = (p < compress_len) ? (p + offset) : -1;
        }
    }
}

}  // namespace dsv41
