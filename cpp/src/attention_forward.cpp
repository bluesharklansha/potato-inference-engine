// ============================================================================
// attention_forward.cpp
// ============================================================================
#include <thread>
#include "attention_forward.hpp"

#include "rope_freq.hpp"

#include "act_quant.hpp"
#include "act_quant_fp4.hpp"

#include <chrono>
#include <cstdio>
#include <set>
#include <cstdlib>
#include <string>

#include "block_forward.hpp"

#include "csa2_compress.hpp"
#include "gpu_weights.hpp"

#include "cuda/gemv_qk.cuh"

#include <cmath>
#include <functional>
#include <vector>
#include <cstring>
#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dsv41 {
namespace {

/// 显式计时：在语句前后取时间戳，无 RAII 作用域歧义。
inline std::chrono::steady_clock::time_point attn_ts() {
    return std::chrono::steady_clock::now();
}

inline void attn_add(double* dst, std::chrono::steady_clock::time_point t0) {
    if (dst == nullptr) return;
    *dst += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count();
}

}  // namespace

// 复用 csa2.cpp 的常驻注意力线程池（避免每次调用 spawn 线程；decode 下
// 每层一次调用，spawn 开销曾是 attn.core 13.5 ms -> 230 ms 的主因）。
void attn_parallel_ranges(
    int64_t n, const std::function<void(int64_t, int64_t)>& fn);




bool load_attn_weights(const GgufLoader& loader, int32_t layer_id,
                       AttnWeights* out, std::string* error,
                       GpuWeightStore* store) {
    if (!out) return false;
    const std::string p = "blk." + std::to_string(layer_id) + ".";

    auto fail = [&](const char* what) {
        if (error) *error = p + what;
        return false;
    };

    if (!weight_by_name(loader, p + "attn_q_a.weight", &out->wq_a))
        return fail("缺少 attn_q_a.weight");
    if (!weight_by_name(loader, p + "attn_q_b.weight", &out->wq_b))
        return fail("缺少 attn_q_b.weight");
    if (!weight_by_name(loader, p + "attn_kv.weight", &out->wkv))
        return fail("缺少 attn_kv.weight");
    if (!weight_by_name(loader, p + "attn_output_a.weight", &out->wo_a))
        return fail("缺少 attn_output_a.weight");
    if (!weight_by_name(loader, p + "attn_output_b.weight", &out->wo_b))
        return fail("缺少 attn_output_b.weight");

    // GPU 常驻（失败不影响加载，只是这批权重走 CPU）
    if (store && store->ready()) {
        auto attach = [&](const char* suffix, QuantWeight* w) {
            if (const GpuTensor* g = store->ensure(loader, p + suffix, nullptr)) {
                w->gpu = g;
            }
        };
        attach("attn_q_a.weight", &out->wq_a);
        attach("attn_q_b.weight", &out->wq_b);
        attach("attn_kv.weight", &out->wkv);
        attach("attn_output_a.weight", &out->wo_a);
        // wo_a 是 8 组块对角，为每组建一个子视图（共享同一次分配）。
        // 视图由 store 持有，AttnWeights 只存裸指针。
        if (out->wo_a.gpu) {
            const int64_t groups = 8;
            const int64_t rows_per_group = out->wo_a.n_out / groups;
            if (rows_per_group > 0) {
                const GpuTensor* views[8] = {nullptr};
                if (store->hold_slice_views(
                        loader, p + "attn_output_a.weight",
                        static_cast<int32_t>(groups), rows_per_group, views,
                        nullptr)) {
                    for (int32_t i = 0; i < 8; ++i) {
                        out->wo_a_groups[i] = views[i];
                    }
                }
            }
        }
        attach("attn_output_b.weight", &out->wo_b);
    }

    // 一维 norm 权重用 dequant_row 取
    auto load_vec = [&](const char* name, std::vector<float>* dst,
                        int32_t expect) -> bool {
        QuantWeight t;
        if (!weight_by_name(loader, p + name, &t)) return false;
        const int64_t n = t.n_in * t.n_out;
        if (n != expect) return false;
        dst->assign(static_cast<size_t>(n), 0.0f);
        // 一维张量：n_in = n, n_out = 1
        return dequant_row(t, 0, dst->data());
    };

    if (!load_vec("attn_q_a_norm.weight", &out->q_norm, 1280))
        return fail("缺少或形状不符 attn_q_a_norm.weight");
    if (!load_vec("attn_kv_a_norm.weight", &out->kv_norm, 512))
        return fail("缺少或形状不符 attn_kv_a_norm.weight");
    if (!load_vec("attn_sinks.weight", &out->attn_sink, 64))
        return fail("缺少或形状不符 attn_sinks.weight");

        // 诊断：dump wq_b 的反量化结果与原始 d 字段
    //
    // 背景：Agent 直读 GGUF 发现所有 Q6_K 的 d 都落在 fp16 denormal 区
    // （指数位恒为 0），且符号随机。这在物理上不合理（d 是 amax 算出的正数）。
    // 如果引擎解出来的也是 1e-5 量级，说明权重整体偏小 1000 倍。
    if (std::getenv("DSV41_DUMP_WQB") != nullptr) {
        std::fprintf(stderr, "[WQB] layer=%d\n", layer_id);

        // 1) 原始 d 字段（Q6_K 块 210 字节，d 在 offset 208）
        const int64_t rb = out->wq_b.row_bytes();
        std::fprintf(stderr,
                     "[WQB] wq_b n_in=%lld n_out=%lld type=%d row_bytes=%lld\n",
                     (long long)out->wq_b.n_in, (long long)out->wq_b.n_out,
                     out->wq_b.type_id, (long long)rb);
        if (out->wq_b.type_id == 14 && rb > 0) {
            const int32_t nblk = static_cast<int32_t>(out->wq_b.n_in / 256);
            for (int32_t b = 0; b < 3 && b < nblk; ++b) {
                const uint8_t* blk =
                    out->wq_b.data + static_cast<int64_t>(b) * 210;
                const uint16_t d_raw =
                    static_cast<uint16_t>(blk[208]) |
                    (static_cast<uint16_t>(blk[209]) << 8);
                const uint32_t exp = (d_raw >> 10) & 0x1F;
                std::fprintf(stderr,
                             "[WQB]   block[%d] d_raw=0x%04X exp=%u\n", b,
                             (unsigned)d_raw, exp);
            }
        }

        // 2) 反量化结果：前 3 行各前 16 个值
        std::vector<float> row(static_cast<size_t>(out->wq_b.n_in));
        for (int32_t r = 0; r < 3 && r < out->wq_b.n_out; ++r) {
            if (!dequant_row(out->wq_b, r, row.data())) break;
            std::fprintf(stderr, "[WQB]   row[%d]:", r);
            for (int32_t k = 0; k < 16; ++k) {
                std::fprintf(stderr, " %.6e", row[static_cast<size_t>(k)]);
            }
            // 该行的 rms
            double ss = 0.0;
            for (int64_t k = 0; k < out->wq_b.n_in; ++k) {
                ss += static_cast<double>(row[static_cast<size_t>(k)]) *
                      row[static_cast<size_t>(k)];
            }
            std::fprintf(stderr, "  rms=%.6e\n",
                         std::sqrt(ss / out->wq_b.n_in));
        }
    }

    return true;
}

void AttnWorkspace::reserve(const AttnParams& p, int32_t dim) {
    // 复用缓冲：容量按最大需求给一次，之后不再分配
    // kv_table 要容纳 window_size + 压缩 latent
    {
        const size_t need_kv =
            static_cast<size_t>(p.window_size + 4096) * p.head_dim;
        if (kv_table.size() < need_kv) kv_table.assign(need_kv, 0.0f);
        const size_t need_idx =
            static_cast<size_t>(p.window_size + 4096) * 2;
        if (all_idx.capacity() < need_idx) all_idx.reserve(need_idx);
        if (score_buf.size() < static_cast<size_t>(4096)) {
            score_buf.assign(4096, 0.0f);
        }
        if (topk_buf.capacity() < static_cast<size_t>(4096)) {
            topk_buf.reserve(4096);
        }
        if (lat_buf.size() < static_cast<size_t>(p.head_dim)) {
            lat_buf.assign(static_cast<size_t>(p.head_dim), 0.0f);
        }
        if (lat_buf2.size() < static_cast<size_t>(p.head_dim)) {
            lat_buf2.assign(static_cast<size_t>(p.head_dim), 0.0f);
        }
        if (kn_buf.size() < static_cast<size_t>(512)) {
            kn_buf.assign(512, 0.0f);
        }
    }

    qr.resize(static_cast<size_t>(p.q_lora_rank));
    q.resize(static_cast<size_t>(p.n_heads) * p.head_dim);

    // 诊断缓冲：只在 dump 开关打开时分配（平时零开销）
    static const bool kDumpAttn = (std::getenv("DSV41_DUMP_ATTN") != nullptr);
    if (kDumpAttn) {
        q_full.resize(static_cast<size_t>(p.n_heads) * p.head_dim);
        kv_full.resize(static_cast<size_t>(p.head_dim));
    }
    kv.resize(static_cast<size_t>(p.head_dim));
    o.resize(static_cast<size_t>(p.n_heads) * p.head_dim);
    o_group.resize(static_cast<size_t>(p.o_lora_rank));
    o_cat.resize(static_cast<size_t>(p.o_groups) * p.o_lora_rank);
    x_out.resize(static_cast<size_t>(dim));
    row_buf.resize(static_cast<size_t>(dim));
    kv_buffer.resize(static_cast<size_t>(p.head_dim));
    idxs.resize(static_cast<size_t>(p.window_size) + p.index_topk);
}

namespace {

/// 对向量尾部 rot_dim 维施加 RoPE（原地）
///
/// 官方 apply_rotary_emb(x[..., -rd:], freqs_cis)
/// 配对方式：i 与 i + rot_dim/2 旋转
namespace {

/// RoPE 的频率与旋转系数缓存。
///
/// 为什么需要：
///   rope_tail 每层被调用 129 次（q 64 头 + kv 1 + o 64 头），
///   每次都在循环里算 pow/cos/sin。
///   而 pow 只依赖 (theta, rot_dim, i)，与 pos 无关；
///   cos/sin 只依赖 (pos, theta, rot_dim)，同一层内 129 次完全相同。
///   预计算后可省约 64 倍的超越函数调用。
struct RopeCache {
    float theta = 0.0f;
    int32_t rot_dim = 0;
    int64_t pos = -1;
    std::vector<float> freq;   // half 个
    std::vector<float> cosv;   // half 个
    std::vector<float> sinv;   // half 个

    void ensure(int32_t rd, float th, int64_t p) {
        const int32_t half = rd / 2;
        if (rot_dim != rd || theta != th) {
            rot_dim = rd;
            theta = th;
            freq.resize(static_cast<size_t>(half));
            for (int32_t i = 0; i < half; ++i) {
                // 官方 precompute_freqs_cis 在 original_seq_len>0 时对低频段做
                // YaRN 线性斜坡（/factor）。本模型：
                //   compress_ratio>0  -> theta=160000 + YaRN(65536, factor=16)
                //   compress_ratio==0 -> theta=10000，无 YaRN
                //
                // 原实现只算了 1/theta^(2i/rd)，**漏掉 YaRN**，导致 38 层的
                // q/kv/压缩 latent/index key 旋转角偏差随位置线性增长
                // （pos=3 时 1e-4，pos=512 时 ~4e-2，长上下文彻底失效）。
                //
                // TODO: 应从 AttnParams.original_seq_len / rope_factor 传入
                //       （这两个字段已存在），而不是按 theta 值判定。
                const int64_t yarn_orig = (th > 10000.0f) ? 65536 : 0;
                freq[static_cast<size_t>(i)] = rope_freq_yarn(
                    i, rd, th, yarn_orig, /*factor=*/16.0f);
            }
            cosv.resize(static_cast<size_t>(half));
            sinv.resize(static_cast<size_t>(half));
            pos = -1;   // 强制重算
        }
        if (pos != p) {
            pos = p;
            for (int32_t i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p) *
                                  freq[static_cast<size_t>(i)];
                cosv[static_cast<size_t>(i)] = std::cos(ang);
                sinv[static_cast<size_t>(i)] = std::sin(ang);
            }
        }
    }
};

// 两个角度（rope_theta 与 compress_rope_theta）各一份缓存。
//
// 原来是 `RopeCache& cache = (g_rope_a.theta == theta) ? a : b;`，
// 而 g_rope_a.theta 初始 0 且从不主动赋值 —— 条件恒假，永远选 b，
// 于是 theta 逐层交替（本模型 10000 / 160000 交替）时每次都要重算频率表。
//
// 改成 LRU 双槽：命中直接返回，未命中替换更久未用的那个。
// 本模型只有 2 个不同的 theta，双槽足够全部命中。
struct RopeCachePair {
    RopeCache a;
    RopeCache b;
    uint64_t a_tick = 0;
    uint64_t b_tick = 0;
    uint64_t tick = 0;

    RopeCache& pick(float theta) {
        if (a.theta == theta) {
            a_tick = ++tick;
            return a;
        }
        if (b.theta == theta) {
            b_tick = ++tick;
            return b;
        }
        // 都没命中：替换更久未用的那个
        if (a_tick <= b_tick) {
            a_tick = ++tick;
            return a;
        }
        b_tick = ++tick;
        return b;
    }
};

RopeCachePair g_rope_pair;

}  // namespace

void rope_tail(float* v, int32_t total, int32_t rot_dim, int64_t pos,
               float theta, bool inverse) {
    if (rot_dim <= 0 || rot_dim > total) return;
    const int32_t offset = total - rot_dim;
    const int32_t half = rot_dim / 2;
    float* r = v + offset;

    RopeCache& cache = g_rope_pair.pick(theta);
    cache.ensure(rot_dim, theta, pos);

    // 配对方式必须与官方一致：**相邻配对**，不是前后半配对。
    //
    // 官方 model.py:392：
    //   x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    //   # unflatten(-1, (-1,2)) 把 [..., d] 变成 [..., d/2, 2]
    //   # view_as_complex 把最后一维 (re, im) 当复数
    //   # => pair k 使用 (x[2k], x[2k+1])
    //
    // 原实现用的是 LLaMA/GPT-NeoX 的前后半配对 (x[i], x[i+half])，
    // 那是另一种约定，数值完全不同。
    //
    // 实测（12 组，见 tools 里的 verify_rope_pairing.py）：
    //   interleaved 吻合 0/12，half-split 吻合 12/12
    //   相对误差 0.23~0.46
    //
    // 症状：pos=0 时 RoPE 是恒等（角度全 0），输出正常；
    //       pos>=1 时立刻崩——这正是我们观察到的。
    const float* cvt = cache.cosv.data();
    const float* svt = cache.sinv.data();
    for (int32_t i = 0; i < half; ++i) {
        const float c = cvt[i];
        const float s0 = svt[i];
        const float s = inverse ? -s0 : s0;
        const float a = r[2 * i];
        const float b = r[2 * i + 1];
        r[2 * i] = a * c - b * s;
        r[2 * i + 1] = a * s + b * c;
    }
}

}  // namespace

// ============================================================================
// 三条路径共用的三段实现
//
// 抽出来的动机：逐 token（decode/prefill）与批量 prefill 必须走**同一份**
// 压缩/索引逻辑和同一份输出投影，否则两条路会慢慢跑偏（历史上已经发生过
// 一次：「读层 24/28/32/36 整块跳过 indexer」）。
// ============================================================================
namespace {

/// ratio>0 的层：compressor + indexer + 写压缩缓存（原第 6 段，行为不变）
///
/// 顺序很重要（官方注释：latent 必须在加 RoPE 之前给 indexer）：
///   a) compressor 产出 latent（仅 kv_source 层）
///   b) indexer 用 **未旋转** 的 latent 生成 index key
///   c) latent 加 RoPE 后写入压缩缓存
///   d) indexer 打分为每个 query 选压缩位置
///
/// 输出：
///   out_idx    压缩位置编号（**组号** 0..compress_len-1，-1 表示无效）
///   out_width  有效个数；0 表示本层没有 indexer 结果（调用方按「全部可见」处理）
///   out_len    compress_len = (pos+1)/ratio，即本 token 能看到多少个压缩位置
bool attn_compress_token(const AttnParams& p, const float* x, int64_t pos,
                         LayerKvCache* cache, AttnWorkspace* ws,
                         AttnCompressState* comp, std::vector<int32_t>* out_idx,
                         int32_t* out_width, int64_t* out_len,
                         std::string* error) {
    (void)error;
    out_idx->clear();
    *out_width = 0;
    *out_len = 0;

    auto* cw = static_cast<const CompressWeights*>(comp->compress_weights);
    auto* cws = static_cast<CompressWorkspace*>(comp->compress_ws);
    auto* iws = static_cast<IndexWorkspace*>(comp->index_ws);

    const int64_t end_pos = pos + 1;
    const int64_t compress_len = end_pos / p.compress_ratio;

    CompressParams cp;
    cp.dim = 5120;
    cp.head_dim = p.head_dim;
    cp.rope_head_dim = p.rope_head_dim;
    cp.q_lora_rank = p.q_lora_rank;
    cp.compress_ratio = p.compress_ratio;
    cp.norm_eps = p.norm_eps;
    cp.compress_rope_theta = p.compress_rope_theta;
    cp.index_n_heads = 32;
    cp.index_head_dim = (comp->index_head_dim > 0) ? comp->index_head_dim : 128;
    cp.index_topk = p.index_topk;

    if (cw && cws && comp->is_kv_source && cache->compress_ratio() > 0) {
        float* latent = ws->lat_buf.data();
        if (compressor_step(*cw, cp, x, pos, cws, latent, nullptr)) {
            // index key 由未旋转的 latent 生成
            if (comp->is_index_source && comp->index_k_table && iws &&
                cw->indexer_valid()) {
                if (matvec_quant(cw->indexer_attn_k, latent,
                                 iws->k_idx.data(), &iws->row_buf)) {
                    // 复用 score_buf 前半段做临时拷贝
                    float* kn = ws->kn_buf.data();
                    std::memcpy(kn, iws->k_idx.data(),
                                static_cast<size_t>(cp.index_head_dim) *
                                    sizeof(float));
                    rms_norm(kn, cw->indexer_k_norm.data(),
                             iws->k_idx.data(), cp.index_head_dim,
                             p.norm_eps);
                    const int64_t grp = pos / p.compress_ratio;
                    // RoPE 位置 ≠ 缓存下标。
                    // 官方 model.py:542：decode 时 freqs 取
                    //   self.freqs_cis[start_pos + 1 - ratio]
                    // 即圆整到本组第一个 token 的绝对位置。
                    const int64_t grope = pos + 1 - p.compress_ratio;
                    // theta 也必须与压缩 latent 相同（官方共用 self.freqs_cis，
                    // 而它按 compress_ratio 选 compress_rope_theta）。
                    write_index_key(iws, comp->index_k_table,
                                    comp->index_k_positions,
                                    cp.index_head_dim, p.rope_head_dim,
                                    grp, grope, p.compress_rope_theta);
                }
            }
            // latent 的 fp4 模拟量化 + RoPE + 写缓存
            //
            // 官方 model.py:759-761 的顺序：apply_rotary_emb -> fp4_act_quant
            // -> 写缓存，两步都在 write_compress_latent 内部按官方顺序完成
            // （fp4_after_rope=true）。indexer 用的是**未量化未旋转**的
            // latent，所以这两步必须在 indexer 之后。
            const int64_t grp = pos / p.compress_ratio;
            const int64_t grope = pos + 1 - p.compress_ratio;
            write_compress_latent(cache, latent, p.head_dim,
                                  p.rope_head_dim, grp, grope,
                                  p.compress_rope_theta,
                                  /*fp4_after_rope=*/true);
        }
    }

    *out_len = compress_len;
    if (compress_len > 0 && iws && cw && cw->indexer_valid() &&
        comp->is_index_source && comp->index_k_table) {
        // index_source 层自己打分
        iws->reserve(cp, compress_len);
        if (ws->score_buf.size() < static_cast<size_t>(compress_len)) {
            ws->score_buf.resize(static_cast<size_t>(compress_len), 0.0f);
        }
        float* scores = ws->score_buf.data();
        if (indexer_scores_layer(*cw, cp, ws->qr.data(), x,
                                 comp->index_k_table,
                                 static_cast<int32_t>(compress_len), pos,
                                 iws, scores, nullptr)) {
            std::vector<int32_t>& tk = ws->topk_buf;
            tk.clear();
            int32_t tw = 0;
            indexer_topk(scores, 1,
                         static_cast<int32_t>(compress_len), p.index_topk,
                         static_cast<int32_t>(compress_len), 0, &tk, &tw);
            comp->out_topk = tk;
            comp->out_topk_width = tw;
            *out_idx = tk;
            *out_width = tw;
        }
    } else if (comp->shared_topk && comp->shared_topk_width > 0) {
        // 非 index_source 层复用上游结果
        *out_idx = *comp->shared_topk;
        *out_width = comp->shared_topk_width;
    }
    return true;
}

/// o（已逆 RoPE）→ act_quant(o) → wo_a 8 组块对角 → wo_b，写 out（dim）
///
/// 原第 9b/10/11 段，行为不变。单独抽出来的原因：批量路径要对 n 个 token
/// 各做一次，而 wo_a 的 8 组共享一次 GPU 同步这段逻辑很容易抄错。
bool attn_out_proj(const AttnWeights& w, const AttnParams& p, float* o,
                   AttnWorkspace* ws, float* out,
                   std::chrono::steady_clock::time_point t_start,
                   std::string* error) {
    const int32_t heads_per_group = p.n_heads / p.o_groups;
    const int32_t group_in = heads_per_group * p.head_dim;   // 4096
    const int32_t group_out = p.o_lora_rank;                 // 1024

    // ---- attention 输出的模拟量化（官方 model.py:787）----
    //
    // act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)
    // 在 wo_a 的 einsum 之前把 o 过一遍 e4m3 舍入。
    // 官方注释：「convert.py dequantizes it to bf16; quantize/dequantize o
    // before einsum」。
    // getenv 每次是 CRT 调用（扫描整个环境块），必须缓存：prefill 每 token
    // 每层都要过这里（n=200 时 8000 次/层）。
    static const bool kNoActq = (std::getenv("DSV41_NO_ACTQ") != nullptr);
    if (!kNoActq) {
        // 官方 model.py:786-787：
        //   o = o.view(bsz, seqlen, self.n_local_groups, -1)     # [*, 8, 4096]
        //   act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)
        // 而 model.py:27 的 fp8_block_size = 32，scale_fmt 非空 -> round_scale=True
        // （即 MXFP 的 2 的幂 scale）。
        //
        // kernel.py:120 的 act_quant 内部 x.view(-1, N) 展平，N 是每行长度，
        // 所以每个 group（4096 个数）单独做块量化，**不跨 group 边界**。
        //
        // 原实现三处错：
        //   block 128（应 32）、round_scale=false（应 true）、
        //   把 32768 个数当一维切块因而跨了 group 边界。
        //
        // 参照引擎 1017-changes.md:29-30：
        //   "a server that feeds wo_a a bf16 o runs 1017 off its training numerics"
        const int32_t group_len = p.n_heads * p.head_dim / p.o_groups;
        for (int32_t g = 0; g < p.o_groups; ++g) {
            act_quant_dequant_inplace(o + static_cast<int64_t>(g) * group_len,
                                      group_len, /*block=*/32,
                                      /*round_scale=*/true);
        }
    }

    const int64_t rb = w.wo_a.row_bytes();
    // 同时检查 n_in 和 n_out。
    // 只检查 n_in 的话，如果 n_out 意外是 65536（3D 分支把 shape[2] 乘进去），
    // 这个检查拦不住，后面按 group_out 切就会越界。
    const int32_t expect_out = p.o_groups * p.o_lora_rank;   // 8 * 1024 = 8192
    if (rb <= 0 || w.wo_a.n_in != group_in || w.wo_a.n_out != expect_out) {
        if (error) {
            *error = "attn_output_a 形状不符：n_in=" +
                     std::to_string(w.wo_a.n_in) + " 期望 " +
                     std::to_string(group_in) + "，n_out=" +
                     std::to_string(w.wo_a.n_out) + " 期望 " +
                     std::to_string(expect_out);
        }
        return false;
    }

    // 批量路径：8 组共用一次同步。
    //
    // 逐组调 gpu_matvec 会做 8 轮「H2D + GEMV + D2H + 同步」，
    // 实测 wo 耗时是 wq_b 的 5.4 倍，而两者计算量相近，
    // 差距几乎全在这 8 次串行往返上。
    bool groups_done_on_gpu = false;
    {
        const int32_t ng = p.o_groups;
        std::vector<const GpuTensor*> wp(static_cast<size_t>(ng), nullptr);
        std::vector<const float*> xp(static_cast<size_t>(ng), nullptr);
        std::vector<float*> yp(static_cast<size_t>(ng), nullptr);
        bool all = (ng > 0 && ng <= 8);
        for (int32_t g = 0; all && g < ng; ++g) {
            if (w.wo_a_groups[g] == nullptr ||
                !gpu_gemv_supported(w.wo_a_groups[g]->type_id)) {
                all = false;
                break;
            }
            wp[static_cast<size_t>(g)] = w.wo_a_groups[g];
            xp[static_cast<size_t>(g)] = o + static_cast<int64_t>(g) * group_in;
            yp[static_cast<size_t>(g)] =
                ws->o_cat.data() + static_cast<int64_t>(g) * group_out;
        }
        if (all) {
            std::string gerr;
            if (gpu_matvec_group(wp.data(), ng, xp.data(), yp.data(), &gerr)) {
                groups_done_on_gpu = true;
            } else {
                // 批量失败就让下面的逐组路径接手，不报错
                if (error) error->clear();
            }
        }
    }

    for (int32_t g = 0; g < p.o_groups && !groups_done_on_gpu; ++g) {
        const float* gin = o + static_cast<int64_t>(g) * group_in;
        float* gout = ws->o_group.data();

        // GPU 优先：每组是一个独立的 4096->1024 量化矩阵。
        //
        // 这段 CPU 循环是剩余耗时的主要来源：每层 8192 次 dequant_row，
        // 40 层累计 33.5 万次。走 GPU 后每组只发一次 GEMV。
        if (g <= 7 && w.wo_a_groups[g] != nullptr &&
            gpu_gemv_supported(w.wo_a_groups[g]->type_id)) {
            if (gpu_matvec(*w.wo_a_groups[g], gin, gout, nullptr)) {
                std::memcpy(
                    ws->o_cat.data() + static_cast<int64_t>(g) * group_out,
                    gout, static_cast<size_t>(group_out) * sizeof(float));
                continue;
            }
        }

        for (int32_t r = 0; r < group_out; ++r) {
            const int64_t row = static_cast<int64_t>(g) * group_out + r;
            if (row >= w.wo_a.n_out) {
                if (error) *error = "attn_output_a 行数不足";
                return false;
            }
            if (!dequant_row(w.wo_a, row, ws->row_buf.data())) {
                if (error) *error = "attn_output_a 反量化失败";
                return false;
            }
            float acc = 0.0f;
            for (int32_t i = 0; i < group_in; ++i) {
                acc += static_cast<float>(ws->row_buf[static_cast<size_t>(i)]) *
                       static_cast<float>(gin[i]);
            }
            gout[r] = static_cast<float>(acc);
        }
        std::memcpy(ws->o_cat.data() + static_cast<int64_t>(g) * group_out,
                    ws->o_group.data(),
                    static_cast<size_t>(group_out) * sizeof(float));
    }

    // ---- wo_b：8192 -> 5120 ----
    //
    // DSV41_WO_SPLIT=1 时把 wo_a / wo_b 分开计时（每 40 层打一行）。
    // attn_wo 合计长期在 200 ms 量级，但 wo_a 的 8 组走批量 GPU、
    // wo_b 是单个 8192x5120，两者必须分开才知道该改哪个。
    static const bool kWoSplit = (std::getenv("DSV41_WO_SPLIT") != nullptr);
    static double wo_a_acc = 0.0, wo_b_acc = 0.0;
    static int wo_cnt = 0;
    const auto _t_wob = std::chrono::steady_clock::now();

    if (!matvec_quant(w.wo_b, ws->o_cat.data(), out, &ws->row_buf)) {
        if (error) *error = "wo_b matvec 失败";
        return false;
    }

    if (kWoSplit) {
        const auto _t2 = std::chrono::steady_clock::now();
        const double wo_b_ms =
            std::chrono::duration<double, std::milli>(_t2 - _t_wob).count();
        // t_start 是调用方在 act_quant(o) 之前取的时间戳，
        // 所以 wo_all 含模拟量化，wo_a = wo_all - wo_b，与拆分前口径一致。
        const double wo_all_ms =
            std::chrono::duration<double, std::milli>(_t2 - t_start).count();
        wo_a_acc += (wo_all_ms - wo_b_ms);
        wo_b_acc += wo_b_ms;
        if (++wo_cnt >= 40) {
            std::fprintf(stderr,
                         "[WO] 40 层: wo_a %.1f ms (%.3f/层)  wo_b %.1f ms (%.3f/层)\n",
                         wo_a_acc, wo_a_acc / 40.0, wo_b_acc, wo_b_acc / 40.0);
            wo_a_acc = wo_b_acc = 0.0;
            wo_cnt = 0;
        }
    }
    return true;
}

}  // namespace

/// 稀疏注意力的批量版：n_q 个 query 共用同一张 kv 表（对应 sparse_attn）。
///
/// **逐位等价性**：每个 (query, head) 的算术次序与 csa2.cpp 的 sparse_attn
/// 完全一致 —— t 递增、同样的 online softmax 更新、同样的 -1 跳过规则。
/// 批量化只改「循环的嵌套顺序」（把 n_q 个 query 放进同一趟 kv 遍历），
/// 不碰任何单个 (m,h) 内部的运算次序，所以 n_q=1 时逐位相同，
/// n_q>1 时每个 query 的结果也应与单独调用 sparse_attn 逐位相同。
///
/// 顺带把 scores_max / sum_exp 从每次调用的 std::vector 分配改成外部缓冲：
/// 原来每个 query 每次都要分配 2 x 64 个 float。
namespace {

template <typename Fn>
void attn_parallel(int64_t n, Fn&& fn) {
    attn_parallel_ranges(
        n, [&fn](int64_t a, int64_t b) { fn(a, b); });
}

// 在线 softmax 更新（沿 d 向量化；先 mul 后 add，不用 FMA -> 逐位一致）
inline void attn_rescale_axpy(float* oh, const float* kvt, float sc, float w,
                              int32_t head_dim) {
    int32_t d = 0;
#if defined(__AVX2__)
    const __m256 vsc = _mm256_set1_ps(sc);
    const __m256 vw = _mm256_set1_ps(w);
    for (; d + 8 <= head_dim; d += 8) {
        const __m256 vo = _mm256_loadu_ps(oh + d);
        const __m256 vk = _mm256_loadu_ps(kvt + d);
        _mm256_storeu_ps(
            oh + d,
            _mm256_add_ps(_mm256_mul_ps(vo, vsc), _mm256_mul_ps(vw, vk)));
    }
#endif
    for (; d < head_dim; ++d) oh[d] = oh[d] * sc + w * kvt[d];
}

inline void attn_scale(float* oh, float inv, int32_t head_dim) {
    int32_t d = 0;
#if defined(__AVX2__)
    const __m256 vi = _mm256_set1_ps(inv);
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), vi));
    }
#endif
    for (; d < head_dim; ++d) oh[d] *= inv;
}

}  // namespace

void sparse_attn_batch(const float* q, const float* kv, const float* attn_sink,
                       const int32_t* idx, int32_t idx_stride, int32_t n_q,
                       int32_t n_kv, int32_t n_heads, int32_t head_dim,
                       int32_t width, float softmax_scale, float* out,
                       float* smax_all, float* ssum_all) {
    constexpr float kNegHuge = -1e30f;
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t total = static_cast<int64_t>(n_q) * n_heads;

    // 并行：(query, head) 两两独立，按 (m,h) 分块。
    // 每个 (m,h) 内部仍是 t 递增 / d 递增的原次序 -> 与串行版逐位相同。
    attn_parallel(total, [&](int64_t b0, int64_t b1) {
        for (int64_t ji = b0; ji < b1; ++ji) {
            const int32_t m = static_cast<int32_t>(ji / n_heads);
            const int32_t h = static_cast<int32_t>(ji % n_heads);
            const float* qh = q + static_cast<int64_t>(m) * q_stride +
                              static_cast<int64_t>(h) * head_dim;
            float* oh = out + static_cast<int64_t>(m) * q_stride +
                        static_cast<int64_t>(h) * head_dim;
            const int32_t* row = idx + static_cast<int64_t>(m) * idx_stride;

            float smax = kNegHuge;
            float ssum = 0.0f;
            std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));

            for (int32_t t = 0; t < width; ++t) {
                const int32_t kvi = row[t];
                if (kvi < 0 || kvi >= n_kv) continue;
                const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;

                float acc = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    acc += qh[d] * kvt[d];
                }
                const float sv = acc * softmax_scale;

                const float new_max = std::max(smax, sv);
                const float sc = std::exp(smax - new_max);
                const float w = std::exp(sv - new_max);
                ssum = ssum * sc + w;
                attn_rescale_axpy(oh, kvt, sc, w, head_dim);
                smax = new_max;
            }

            const float sink = attn_sink ? attn_sink[h] : kNegHuge;
            ssum += std::exp(sink - smax);

            if (ssum > 0.0f) {
                const float inv = 1.0f / ssum;
                attn_scale(oh, inv, head_dim);
            } else {
                std::memset(oh, 0,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }

            if (smax_all != nullptr) smax_all[ji] = smax;
            if (ssum_all != nullptr) ssum_all[ji] = ssum;
        }
    });
}


bool attn_forward_token(const AttnWeights& w, const AttnParams& p,
                        const float* x, int64_t pos, LayerKvCache* cache,
                        AttnWorkspace* ws, float* out, std::string* error,
                        AttnCompressState* comp) {
    if (!w.valid() || !x || !cache || !ws || !out) {
        if (error) *error = "参数为空";
        return false;
    }
    if (!cache->ready()) {
        if (error) *error = "KV 缓存未初始化";
        return false;
    }

    const int32_t dim = p.n_heads > 0 ? 5120 : 5120;   // hidden_size 固定 5120
    ws->reserve(p, dim);

    // 环境变量只读一次（MSVC std::getenv 每次扫描环境块，实测 ~5us；
    // 原来在 64 个头的 q RoPE 循环里每头调一次 -> attn.rope 13.6ms/token）。
    static const bool kNoActq = (std::getenv("DSV41_NO_ACTQ") != nullptr);
    static const bool kNoRope = (std::getenv("DSV41_NO_ROPE") != nullptr);
    static const bool kNoInvRope =
        (std::getenv("DSV41_NO_INV_ROPE") != nullptr);
    static const bool kAttnStats = (std::getenv("DSV41_ATTN_STATS") != nullptr);
    static const char* const kDumpAttn = std::getenv("DSV41_DUMP_ATTN");
    static const bool kZeroAttn = (std::getenv("DSV41_ZERO_ATTN") != nullptr);

    // ---- 1. qr = q_norm(wq_a(x)) ----
    const auto _t_qr = attn_ts();
    if (p.pre_qr != nullptr) {
        // 批量 prefill：调用方已用 x-batched 内核算好并做过 q_norm
        std::memcpy(ws->qr.data(), p.pre_qr,
                    static_cast<size_t>(p.q_lora_rank) * sizeof(float));
    } else {
        if (!matvec_quant(w.wq_a, x, ws->qr.data(), &ws->row_buf)) {
            if (error) *error = "wq_a matvec 失败";
            return false;
        }
        // 原地：rms_norm 先算 ss 再写 out，x/out 同址安全
        rms_norm(ws->qr.data(), w.q_norm.data(), ws->qr.data(), p.q_lora_rank,
                 p.norm_eps);
    }
    attn_add(&block_profile().attn_qr_ms, _t_qr);

    // ---- 2. q = wq_b(qr)，然后 view 成 (n_heads, head_dim) ----
    const auto _t_q = attn_ts();
    if (p.pre_q != nullptr) {
        std::memcpy(ws->q.data(), p.pre_q,
                    static_cast<size_t>(p.n_heads) * p.head_dim * sizeof(float));
    } else if (!matvec_quant(w.wq_b, ws->qr.data(), ws->q.data(),
                             &ws->row_buf)) {
        if (error) *error = "wq_b matvec 失败";
        return false;
    }
    attn_add(&block_profile().attn_q_ms, _t_q);

    // ---- 3. 对每个头施加 RoPE（只作用在尾部 rope_head_dim 维）----
    const auto _t_rope = attn_ts();        // dump 用：RoPE 之前的原始 q
        if (!ws->q_full.empty()) {
            std::memcpy(ws->q_full.data(), ws->q.data(),
                        static_cast<size_t>(p.n_heads) * p.head_dim *
                            sizeof(float));
        }

    for (int32_t h = 0; h < p.n_heads; ++h) {
        float* qh = ws->q.data() + static_cast<int64_t>(h) * p.head_dim;
        if (kNoRope) continue;
        // rope_theta 必须与 kv 用同一个！
        //
        // 官方 model.py 里 q 和 kv 共用同一个 freqs_cis，而 freqs_cis 在
        // __init__ 里按 compress_ratio 选定 theta：
        //   compress_ratio > 0 -> compress_rope_theta (160000) + YaRN
        //   否则               -> rope_theta (10000)
        //
        // 原来 q 恒用 rope_theta、kv 按 compress_ratio 选，
        // 于是层 2-39（38 层）的 q 和 k 旋转角度完全不同，
        // q·k 内积彻底错乱 —— attention 输出等于噪声。
        const float rtheta =
            (p.compress_ratio > 0) ? p.compress_rope_theta : p.rope_theta;
        {
            static std::set<int32_t> seen;
            if (seen.insert(p.compress_ratio).second) {
                std::fprintf(stderr,
                             "[ROPE] 首次遇到 compress_ratio=%d -> theta=%.0f\n",
                             p.compress_ratio, rtheta);
            }
        }
        rope_tail(qh, p.head_dim, p.rope_head_dim, pos, rtheta, false);
    }
    attn_add(&block_profile().attn_rope_ms, _t_rope);

    // ---- 4. kv = kv_norm(wkv(x))，单头 ----
    const auto _t_kv = attn_ts();
    if (p.pre_kv != nullptr) {
        // 批量 prefill：调用方已算好并做过 kv_norm
        std::memcpy(ws->kv.data(), p.pre_kv,
                    static_cast<size_t>(p.head_dim) * sizeof(float));
    } else {
        if (!matvec_quant(w.wkv, x, ws->kv.data(), &ws->row_buf)) {
            if (error) *error = "wkv matvec 失败";
            return false;
        }
        // 原地做 norm（rms_norm 先算 ss 再写 out，同址安全）
        rms_norm(ws->kv.data(), w.kv_norm.data(), ws->kv.data(), p.head_dim,
                 p.norm_eps);
    }    // dump 用：RoPE 之前的原始 kv
    if (!ws->kv_full.empty()) {
        std::memcpy(ws->kv_full.data(), ws->kv.data(),
                    static_cast<size_t>(p.head_dim) * sizeof(float));
    }

    if (!kNoRope)
        rope_tail(ws->kv.data(), p.head_dim, p.rope_head_dim, pos,
                  p.compress_ratio > 0 ? p.compress_rope_theta : p.rope_theta,
                  false);
    attn_add(&block_profile().attn_kv_ms, _t_kv);

    if (kAttnStats) {
        double ss_q = 0.0, ss_kv = 0.0;
        for (int32_t i = 0; i < p.n_heads * p.head_dim; ++i) {
            const double v = ws->q[static_cast<size_t>(i)];
            ss_q += v * v;
        }
        for (int32_t i = 0; i < p.head_dim; ++i) {
            const double v = ws->kv[static_cast<size_t>(i)];
            ss_kv += v * v;
        }
        const double qr = std::sqrt(ss_q / (p.n_heads * p.head_dim));
        const double kvr = std::sqrt(ss_kv / p.head_dim);
        double mx_kv = 0.0;
        for (int32_t i = 0; i < p.head_dim; ++i) {
            const double v = std::fabs(ws->kv[static_cast<size_t>(i)]);
            if (v > mx_kv) mx_kv = v;
        }
        std::fprintf(stderr,
                     "[ASTAT] ratio=%d pos=%lld q_rms=%.4f kv_rms=%.4f kv_max=%.4f\n",
                     p.compress_ratio, (long long)pos, qr, kvr, mx_kv);
    }

    // ---- 4b. kv 的模拟量化（官方 model.py:708 act_quant(..., inplace=True)）----
    //
    // 官方对滑窗 KV 做 block-wise e4m3 量化再反量化。
    // fp8_block_size 默认 128，但 V4.1 的 KV 是 block 32（见 reference repo
    // 的 11-v41-kv-layout.patch：「SWA KV as all 512 values in e4m3
    // blocks of 32 with UE8M0 scales」）。
    if (!kNoActq) {
        act_quant_dequant_inplace(ws->kv.data(), p.head_dim, 32, true);
    }

    // ---- 5. 写入滑窗缓存 ----
    const auto _t_write = attn_ts();
    if (!cache->write_window(pos, ws->kv.data())) {
        if (error) *error = "write_window 失败";
        return false;
    }
    attn_add(&block_profile().attn_write_ms, _t_write);

    // ---- 6. 压缩路径（ratio > 0 且提供了 comp 状态时）----
    //
    // compressor / indexer / 写压缩缓存这一整段抽在 attn_compress_token 里，
    // 与批量路径（attn_forward_batch）共用同一份实现，避免两条路各写一遍。
    //
    // 顺序很重要（官方注释：latent 必须在加 RoPE 之前给 indexer）：
    //   a) compressor 产出 latent（仅 kv_source 层）
    //   b) indexer 用 **未旋转** 的 latent 生成 index key
    //   c) latent 加 RoPE 后写入压缩缓存
    //   d) indexer 打分为每个 query 选压缩位置
    int64_t compress_used = 0;
    std::vector<int32_t> compress_idxs;
    int32_t compress_idx_width = 0;

    const auto _t_comp = attn_ts();
    if (comp && p.compress_ratio > 0) {
        if (!attn_compress_token(p, x, pos, cache, ws, comp, &compress_idxs,
                                 &compress_idx_width, &compress_used, error)) {
            return false;
        }
    }

    // 压缩路径计时收尾
    attn_add(&block_profile().attn_comp_ms, _t_comp);

    // ---- 6b. 构造滑窗索引 ----
    // widx 很小（window_size 个），用固定容量避免每层分配
    static thread_local std::vector<int32_t> widx;
    widx.clear();
    int32_t wwidth = 0;
    window_topk_idxs(p.window_size, 1, pos, &widx, &wwidth);

    // ---- 7. 读出滑窗里的 KV ----
    //
    // ★ sparse_attn 把 idxs 的值直接当 kv 表的行索引，
    //   而 widx 里存的是**环形槽号**（0..window_size-1）。
    //   所以 kv_table 必须按「槽号」索引，长度 = window_size。
    //
    //   早期版本把 KV 顺序读到 s=0..n_kv-1 的行里，再用槽号去查，
    //   结果 pos=1 时 widx=[-1,...,0,1] 会查到空行，输出全零。
    const int32_t n_kv = p.window_size;
    // 复用 workspace 缓冲：每层分配+清零 256 KB 是纯浪费
    float* kv_table = ws->kv_table.data();
    std::memset(kv_table, 0,
                static_cast<size_t>(n_kv) * p.head_dim * sizeof(float));
    for (int32_t slot = 0; slot < p.window_size; ++slot) {
        cache->read_window(slot, kv_table +
                                      static_cast<int64_t>(slot) * p.head_dim);
    }

    // ---- 8. 拼接索引：滑窗槽 + 压缩 latent ----
    //
    // kv_table 需要同时容纳：
    //   [0, window_size)                 滑窗环形槽
    //   [window_size, window_size+cplen) 压缩 latent
    ws->all_idx.assign(widx.begin(), widx.end());
    std::vector<int32_t>& all_idx = ws->all_idx;
    int32_t all_width = wwidth;
    int32_t total_kv = n_kv;

    // 压缩 KV 的装配与索引追加要分开。
    //
    // 官方 model.py:776-779 所有 ratio>0 层都做：
    //     kv = torch.cat([kv, compress_kv], dim=1)
    //     topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
    //
    // 原来的实现要求 compress_idx_width > 0 才装配 KV，导致
    // **没有 indexer 的非 source 层完全没有压缩 KV**
    // （日志里就是 total_kv=128 而不是 129）。
    //
    // 现在：
    //   装配 KV   —— 只要 compress_used > 0 就做
    //   追加索引 —— 有 indexer 结果就用，没有就用全部位置
    if (compress_used > 0 && cache) {
        // 用 lat_buf2：lat_buf 里此刻是压缩器输出的 latent，不能覆盖
        float* lat = ws->lat_buf2.data();
        const size_t need_kv =
            (static_cast<size_t>(n_kv) + static_cast<size_t>(compress_used)) *
            p.head_dim;
        if (ws->kv_table.size() < need_kv) {
            ws->kv_table.resize(need_kv, 0.0f);
            kv_table = ws->kv_table.data();
        }
        std::memset(kv_table + static_cast<int64_t>(n_kv) * p.head_dim, 0,
                    static_cast<size_t>(compress_used) * p.head_dim *
                        sizeof(float));
        int64_t n_read = 0;
        for (int64_t g = 0; g < compress_used; ++g) {
            if (!cache->read_compress(g, lat)) break;
            std::memcpy(kv_table +
                            (static_cast<int64_t>(n_kv) + g) * p.head_dim,
                        lat,
                        static_cast<size_t>(p.head_dim) * sizeof(float));
            ++n_read;
        }
        total_kv = n_kv + static_cast<int32_t>(n_read);

        if (compress_idx_width > 0) {
            // 有 indexer：用它的 top-k 结果
            for (int32_t i = 0; i < compress_idx_width; ++i) {
                const int32_t ci = compress_idxs[static_cast<size_t>(i)];
                if (ci < 0 || ci >= static_cast<int32_t>(n_read)) {
                    all_idx.push_back(-1);
                } else {
                    all_idx.push_back(n_kv + ci);
                }
            }
            all_width += compress_idx_width;
        } else if (n_read > 0) {
            // 没有 indexer：全部压缩位置都参与。
            //
            // 官方没有 indexer 的层 compress_idxs 就是 arange(compress_len)。
            // 短上下文时 compress_len 很小（pos=1 时只有 1 个），不会爆预算。
            for (int64_t g = 0; g < n_read; ++g) {
                all_idx.push_back(n_kv + static_cast<int32_t>(g));
            }
            all_width += static_cast<int32_t>(n_read);
            compress_idx_width = static_cast<int32_t>(n_read);
        }

        compress_used = n_read;
    }

    {
        static std::set<int32_t> seen;
        const int32_t key = p.compress_ratio * 10000 + compress_used * 100 +
                            compress_idx_width;
        if (seen.insert(key).second) {
            std::fprintf(stderr,
                         "[COMP] ratio=%d compress_used=%lld idx_width=%d all_width=%d total_kv=%d is_src=%d\n",
                         p.compress_ratio, (long long)compress_used,
                         compress_idx_width, all_width, total_kv,
                         comp ? (int)comp->is_kv_source : -1);
        }
    }

    // ---- 8b. sparse attention ----
    const auto _t_core = attn_ts();
    {
        const float softmax_scale =
            1.0f / std::sqrt(static_cast<float>(p.head_dim));
        sparse_attn(ws->q.data(), kv_table, w.attn_sink.data(),
                    all_idx.data(), 1, total_kv, p.n_heads, p.head_dim,
                    all_width, softmax_scale, ws->o.data());
    }
    attn_add(&block_profile().attn_core_ms, _t_core);

    // ---- dump 给 numpy 对照（DSV41_DUMP_ATTN=<prefix>）----
    //
    // 只 dump 第一次（pos=0 的第一层），避免写爆磁盘。
    // 文件格式见 cpp/tools/diag_dump_attn.cpp 的说明。
    if (const char* dp = kDumpAttn) {
        // 文件名带层号和 pos，避免不同层互相覆盖。
        //
        // 原来只用 _pNN，同一 pos 的 40 层全写同一个文件名，
        // 后写的覆盖先写的 —— 结果拿到的数据来源不明
        // （meta 写 compress_ratio=1，但层 0 实际应为 0）。
        char tag[64];
        std::snprintf(tag, sizeof(tag), "_L%02d_p%02lld", p.layer_id,
                      (long long)pos);
        // 只 dump 前 4 层，每层前 4 个 pos
        static int dumped = 0;
        // 层范围可配置：DSV41_DUMP_LAYERS="25,26,27,28,29"
        // 默认 0-3。用来验证 Q6_K(0-26) 和 Q5_K(27-39) 的跨类型边界。
        static int g_lo = -1, g_hi = -1;
        if (g_lo < 0) {
            g_lo = 0; g_hi = 3;
            if (const char* ls = std::getenv("DSV41_DUMP_LAYERS")) {
                const std::string s2(ls);
                const size_t c = s2.find(',');
                if (c != std::string::npos) {
                    g_lo = std::atoi(s2.substr(0, c).c_str());
                    g_hi = std::atoi(s2.substr(c + 1).c_str());
                }
            }
        }
        if (dumped < 64 && p.layer_id >= g_lo && p.layer_id <= g_hi && pos < 4) {
            ++dumped;
            const std::string pre = std::string(dp) + tag;
            auto wr = [](const std::string& path, const void* data, size_t bytes) {
                FILE* f = std::fopen(path.c_str(), "wb");
                if (f) {
                    std::fwrite(data, 1, bytes, f);
                    std::fclose(f);
                }
            };
            wr(pre + "_q.bin", ws->q.data(),
               static_cast<size_t>(p.n_heads) * p.head_dim * sizeof(float));
            wr(pre + "_kv.bin", kv_table,
               static_cast<size_t>(total_kv) * p.head_dim * sizeof(float));
            wr(pre + "_sink.bin", w.attn_sink.data(),
               static_cast<size_t>(p.n_heads) * sizeof(float));
            wr(pre + "_idx.bin", all_idx.data(),
               static_cast<size_t>(all_width) * sizeof(int32_t));
            // 前置链路（供独立实现二分定位）
            wr(pre + "_norm_out.bin", x,
               static_cast<size_t>(dim) * sizeof(float));
            wr(pre + "_qr.bin", ws->qr.data(),
               static_cast<size_t>(p.q_lora_rank) * sizeof(float));
            if (!ws->q_full.empty()) {
                wr(pre + "_q_full.bin", ws->q_full.data(),
                   static_cast<size_t>(p.n_heads) * p.head_dim * sizeof(float));
            }
            if (!ws->kv_full.empty()) {
                wr(pre + "_kv_full.bin", ws->kv_full.data(),
                   static_cast<size_t>(p.head_dim) * sizeof(float));
            }
            wr(pre + "_o.bin", ws->o.data(),
               static_cast<size_t>(p.n_heads) * p.head_dim * sizeof(float));
            FILE* m = std::fopen((pre + "_meta.txt").c_str(), "w");
            if (m) {
                std::fprintf(m,
                             "n_heads %d\nhead_dim %d\ntotal_kv %d\n"
                             "all_width %d\nscale %.10f\n"
                             "compress_ratio %d\npos %lld\nlayer %d\n",
                             p.n_heads, p.head_dim, total_kv, all_width,
                             1.0 / std::sqrt(static_cast<float>(p.head_dim)),
                             p.compress_ratio, (long long)pos, p.layer_id);
                std::fclose(m);
            }
            std::fprintf(stderr,
                         "[DUMP] 已写 %s_*.bin  n_heads=%d head_dim=%d "
                         "total_kv=%d all_width=%d\n",
                         dp, p.n_heads, p.head_dim, total_kv, all_width);
        }
    }

    // ---- 9. 输出也做一次逆 RoPE ----
    //
    // 这段原来不在任何计时区间内，属于「未计入」的耗时。
    // 64 次 rope_tail 调用，每次 32 对旋转，不算免费。
    const auto _t_rope2 = attn_ts();
    // A/B：DSV41_NO_INV_ROPE=1 时跳过输出逆旋转
    if (!kNoInvRope) {
        if (!kNoRope) {
        for (int32_t h = 0; h < p.n_heads; ++h) {
            float* oh = ws->o.data() + static_cast<int64_t>(h) * p.head_dim;
            const float rtheta = (p.compress_ratio > 0) ? p.compress_rope_theta
                                                        : p.rope_theta;
            rope_tail(oh, p.head_dim, p.rope_head_dim, pos, rtheta, true);
        }
        }
    }
    attn_add(&block_profile().attn_rope_ms, _t_rope2);

    const auto _t_wo = attn_ts();

    // ---- 9b/10/11. 输出投影：act_quant(o) -> wo_a（8 组）-> wo_b ----
    //
    // 三段都抽在 attn_out_proj 里，与批量路径共用。
    // DSV41_WO_SPLIT 的 wo_a/wo_b 分段计时用 t_start=_t_wo，
    // 与拆分前的口径一致（wo_all 含 9b，wo_a = wo_all - wo_b）。
    if (!attn_out_proj(w, p, ws->o.data(), ws, out, _t_wo, error)) {
        return false;
    }

    attn_add(&block_profile().attn_wo_ms, _t_wo);

    // A/B：DSV41_ZERO_ATTN=1 时把 attention 输出置零，
    // 用来判断 attention 到底贡献了多少（如果置零后 logits 几乎不变，说明它没起作用）
    if (kZeroAttn) {
        for (int32_t i = 0; i < dim; ++i) out[i] = 0.0f;
    }

    return true;
}

// ---------------------------------------------------------------------------
// 批量 prefill：n 个 token 的 attention 一次算完
// ---------------------------------------------------------------------------

void AttnBatchWorkspace::reserve(const AttnParams& p, int32_t dim, int32_t n,
                                 int32_t max_compress) {
    const size_t qs = static_cast<size_t>(n) * p.n_heads * p.head_dim;
    if (q.size() < qs) {
        q.assign(qs, 0.0f);
        o.assign(qs, 0.0f);
    }
    const size_t kvs = static_cast<size_t>(n) * p.head_dim;
    if (kv.size() < kvs) kv.assign(kvs, 0.0f);
    const size_t cats = static_cast<size_t>(n) * p.o_groups * p.o_lora_rank;
    if (o_cat.size() < cats) o_cat.assign(cats, 0.0f);

    // kv 表：[滑窗快照 win 行][本批 n 行][压缩 latent 若干行]
    const int32_t cmax = (max_compress > 0) ? max_compress : 1;
    const size_t rows = static_cast<size_t>(p.window_size) + n + cmax;
    if (kv_table.size() < rows * p.head_dim) {
        kv_table.assign(rows * p.head_dim, 0.0f);
    }
    // 每行索引的上限：滑窗（window_size）+ 本批（n）+ 压缩（max_compress）
    const int32_t stride = p.window_size + n + cmax + 1;
    if (stride > idx_stride) idx_stride = stride;
    const size_t need_idx = static_cast<size_t>(n) * idx_stride;
    if (idx.size() < need_idx) idx.assign(need_idx, -1);
    cidx_stride = cmax;
    if (cidx.size() < static_cast<size_t>(n) * cidx_stride) {
        cidx.assign(static_cast<size_t>(n) * cidx_stride, -1);
    }
    const size_t ns = static_cast<size_t>(n) * p.n_heads;
    if (smax.size() < ns) {
        smax.assign(ns, 0.0f);
        ssum.assign(ns, 0.0f);
    }
    if (snap.size() < static_cast<size_t>(p.window_size)) {
        snap.assign(static_cast<size_t>(p.window_size), -1);
    }
    if (clen.size() < static_cast<size_t>(n)) {
        clen.assign(static_cast<size_t>(n), 0);
        cwid.assign(static_cast<size_t>(n), 0);
    }
    row_buf.resize(static_cast<size_t>(dim));
}

bool attn_forward_batch(const AttnWeights& w, const AttnParams& p,
                        const AttnBatchToken* toks, int32_t n, int64_t pos0,
                        LayerKvCache* cache, const AttnBatchInputs& in,
                        AttnBatchWorkspace* bs, std::string* error) {
    if (!w.valid() || toks == nullptr || n <= 0 || cache == nullptr ||
        bs == nullptr) {
        if (error) *error = "attn_forward_batch 参数为空";
        return false;
    }
    if (!cache->ready()) {
        if (error) *error = "KV 缓存未初始化";
        return false;
    }
    if (pos0 < 0) {
        if (error) *error = "attn_forward_batch 位置为负";
        return false;
    }

    const int32_t dim = 5120;   // hidden_size 固定（与 attn_forward_token 一致）
    const int32_t hd = p.head_dim;
    const int32_t nh = p.n_heads;
    const int32_t qsr = nh * hd;
    const int32_t win = p.window_size;
    if (win <= 0 || hd % 32 != 0) {
        if (error) *error = "attn_forward_batch 形状不支持";
        return false;
    }

    // 本批最后一个 token 能看到的压缩位置数（组数）
    const int32_t cplen_max =
        (p.compress_ratio > 0)
            ? static_cast<int32_t>((pos0 + n) / p.compress_ratio) : 0;
    bs->reserve(p, dim, n, cplen_max);

    const bool pre_ok =
        (in.qr != nullptr && in.q != nullptr && in.kv != nullptr);
    static const bool no_rope = (std::getenv("DSV41_NO_ROPE") != nullptr);
    static const bool no_actq = (std::getenv("DSV41_NO_ACTQ") != nullptr);
    const float rtheta =
        (p.compress_ratio > 0) ? p.compress_rope_theta : p.rope_theta;

    // ---- A/B：批量 vs 逐 token（DSV41_AB_ATTN=1，默认关）----
    //
    // 在同一层、同一批 token、**同一份缓存状态**上各算一遍：
    //   参考 = 逐 token 调 attn_forward_token
    //   被测 = 本函数的批量路径
    // 参考路径会写 KV，所以先快照窗口字节，算完再恢复 —— 否则批量路径的
    // 「快照」里会混进本批自己的 KV，可见集合就不是同一个了。
    // 压缩缓存不必恢复：每个 token 只写自己那一组，重复写是同值的。
    static const bool kAbAttn = std::getenv("DSV41_AB_ATTN") != nullptr;
    static const int32_t kAbLayer = [] {
        const char* v = std::getenv("DSV41_AB_ATTN_LAYER");
        return (v != nullptr) ? std::atoi(v) : 0;
    }();
    std::vector<float> ab_ref;
    std::vector<int32_t> ab_ref_cnt;
    if (kAbAttn && (kAbLayer < 0 || p.layer_id == kAbLayer)) {
        std::vector<uint8_t> win_snap;
        if (!cache->save_window(&win_snap)) {
            if (error) *error = "A/B 窗口快照失败";
            return false;
        }
        ab_ref.assign(static_cast<size_t>(n) * dim, 0.0f);
        ab_ref_cnt.assign(static_cast<size_t>(n), 0);
        // ★ 压缩器的组内状态必须一起快照/恢复。
        //
        // compressor_step 在「组已填满」时会**就地**把 score_state 里的 gate
        // 原值改写成 exp 值（softmax 的一步），所以同一个 token 再跑一遍拿到
        // 的组内权重是上一次的残值 —— 实测同一组 latent 第二遍差 3.72e-1。
        // 这是压缩器本身的既有写法（正常流程每组只消费一次，无害），
        // 但对拍必须把状态摆回原样，否则比的不是同一件事。
        std::vector<CompressWorkspace> comp_snap(static_cast<size_t>(n));
        for (int32_t t = 0; t < n; ++t) {
            if (toks[t].comp != nullptr &&
                toks[t].comp->compress_ws != nullptr) {
                comp_snap[static_cast<size_t>(t)] =
                    *static_cast<CompressWorkspace*>(toks[t].comp->compress_ws);
            }
        }
        for (int32_t t = 0; t < n; ++t) {
            AttnParams pt = p;
            if (pre_ok) {
                pt.pre_qr = in.qr + static_cast<int64_t>(t) * p.q_lora_rank;
                pt.pre_q = in.q + static_cast<int64_t>(t) * qsr;
                pt.pre_kv = in.kv + static_cast<int64_t>(t) * hd;
            } else {
                pt.pre_qr = nullptr;
                pt.pre_q = nullptr;
                pt.pre_kv = nullptr;
            }
            std::string re;
            float* ref_t = ab_ref.data() + static_cast<int64_t>(t) * dim;
            if (!attn_forward_token(w, pt, toks[t].x, pos0 + t, cache,
                                    toks[t].ws, ref_t, &re, toks[t].comp)) {
                if (error) *error = "AB 参考路径失败: " + re;
                return false;
            }
            // 参考路径把可见集合留在 ws->all_idx（kv 表行号），
            // 只统计有效条数用于「集合规模」校验。
            int32_t cnt = 0;
            for (size_t i = 0; i < toks[t].ws->all_idx.size(); ++i) {
                if (toks[t].ws->all_idx[i] >= 0) ++cnt;
            }
            ab_ref_cnt[static_cast<size_t>(t)] = cnt;
        }
        if (!cache->restore_window(win_snap)) {
            if (error) *error = "A/B 窗口恢复失败";
            return false;
        }
        // 把压缩器状态摆回参考计算之前的样子（见上面 comp_snap 的说明）
        for (int32_t t = 0; t < n; ++t) {
            if (toks[t].comp != nullptr &&
                toks[t].comp->compress_ws != nullptr) {
                *static_cast<CompressWorkspace*>(toks[t].comp->compress_ws) =
                    comp_snap[static_cast<size_t>(t)];
            }
        }
    }


    // ---- 1. 逐 token：q / kv（含 RoPE、模拟量化）+ 压缩段 ----
    //
    // 这一段必须按 pos 升序逐 token 做：压缩器池化状态、index_k_table、
    // 压缩缓存写入全是顺序语义（token t 的 latent 依赖同组内更早的 token）。
    // 但它很便宜（每 token 两次 512 维 RoPE + 一次块量化），
    // 真正贵的是后面的注意力核心与输出投影。
    double ms_q = 0.0, ms_kv = 0.0, ms_rope = 0.0, ms_comp = 0.0;
    std::vector<int32_t> ctmp;
    for (int32_t t = 0; t < n; ++t) {
        const int64_t pos = pos0 + t;
        AttnWorkspace* tw = toks[t].ws;
        if (toks[t].x == nullptr || toks[t].out == nullptr || tw == nullptr) {
            if (error) *error = "attn_forward_batch token 上下文为空";
            return false;
        }
        tw->reserve(p, dim);

        float* qt = bs->q.data() + static_cast<int64_t>(t) * qsr;
        float* kvt = bs->kv.data() + static_cast<int64_t>(t) * hd;

        const auto _t1 = attn_ts();
        if (pre_ok) {
            std::memcpy(qt, in.q + static_cast<int64_t>(t) * qsr,
                        static_cast<size_t>(qsr) * sizeof(float));
            std::memcpy(tw->qr.data(),
                        in.qr + static_cast<int64_t>(t) * p.q_lora_rank,
                        static_cast<size_t>(p.q_lora_rank) * sizeof(float));
            std::memcpy(kvt, in.kv + static_cast<int64_t>(t) * hd,
                        static_cast<size_t>(hd) * sizeof(float));
            ms_q += 0.0;
        } else {
            // 与逐 token 路径同构：wq_a -> q_norm -> wq_b / wkv -> kv_norm
            if (!matvec_quant(w.wq_a, toks[t].x, tw->qr.data(), &tw->row_buf)) {
                if (error) *error = "批量 wq_a matvec 失败";
                return false;
            }
            rms_norm(tw->qr.data(), w.q_norm.data(), tw->qr.data(),
                     p.q_lora_rank, p.norm_eps);
            if (!matvec_quant(w.wq_b, tw->qr.data(), qt, &tw->row_buf)) {
                if (error) *error = "批量 wq_b matvec 失败";
                return false;
            }
            if (!matvec_quant(w.wkv, toks[t].x, kvt, &tw->row_buf)) {
                if (error) *error = "批量 wkv matvec 失败";
                return false;
            }
            rms_norm(kvt, w.kv_norm.data(), kvt, hd, p.norm_eps);
            attn_add(&ms_q, _t1);
        }

        // RoPE：q 逐头（只作用尾部 rope_head_dim），kv 单头
        const auto _t2 = attn_ts();
        if (!no_rope) {
            for (int32_t h = 0; h < nh; ++h) {
                rope_tail(qt + static_cast<int64_t>(h) * hd, hd,
                          p.rope_head_dim, pos, rtheta, false);
            }
            rope_tail(kvt, hd, p.rope_head_dim, pos, rtheta, false);
        }

        // kv 的模拟量化（官方 act_quant(..., inplace=True)，block 32）
        if (!no_actq) act_quant_dequant_inplace(kvt, hd, 32, true);
        attn_add(&ms_rope, _t2);

        // 压缩段（compressor + indexer + 写压缩缓存）
        const auto _t3 = attn_ts();
        int64_t clen = 0;
        int32_t cwid = 0;
        if (p.compress_ratio > 0 && toks[t].comp != nullptr) {
            if (!attn_compress_token(p, toks[t].x, pos, cache, tw,
                                     toks[t].comp, &ctmp, &cwid, &clen,
                                     error)) {
                return false;
            }
        }
        bs->clen[t] = static_cast<int32_t>(clen);
        bs->cwid[t] = cwid;
        if (cwid > 0) {
            int32_t* crow =
                bs->cidx.data() + static_cast<int64_t>(t) * bs->cidx_stride;
            const int32_t cc = std::min(cwid, bs->cidx_stride);
            for (int32_t i = 0; i < cc; ++i) crow[i] = ctmp[i];
        }
        attn_add(&ms_comp, _t3);
        (void)ms_kv;
    }
    block_profile().attn_q_ms += ms_q;
    block_profile().attn_rope_ms += ms_rope;
    block_profile().attn_comp_ms += ms_comp;

    // ---- 2. 滑窗快照 + 批量写 KV ----
    const auto _t_write = attn_ts();
    {
        // 快照 = 本批写入之前的槽，整批只解一遍（原来每个 token 各解一遍
        // 128 x 512 = 256 KB）。kv 表的行号就是槽号，与逐 token 路径一致。
        float* base = bs->kv_table.data();
        std::memset(base, 0, static_cast<size_t>(win) * hd * sizeof(float));
        for (int32_t slot = 0; slot < win; ++slot) {
            cache->read_window(slot, base + static_cast<int64_t>(slot) * hd);
        }
        // 快照的环序索引（最旧 -> 最新），未写过的槽是 -1。
        // 与 csa2.cpp 的 window_topk_idxs（decode 分支）同构，只是 start_pos
        // 取 pos0-1 —— 本批还没写，它才是「最后写过的位置」。
        const int32_t oldest =
            (pos0 > 0) ? static_cast<int32_t>((pos0 - 1) % win) + 1 : 0;
        int32_t k = 0;
        for (int32_t i = oldest; i < win; ++i) {
            bs->snap[k++] = (pos0 > 0 && i <= pos0 - 1) ? i : -1;
        }
        for (int32_t i = 0; i < oldest; ++i) {
            bs->snap[k++] = (pos0 > 0 && i <= pos0 - 1) ? i : -1;
        }
        // 批量写 KV：一遍 n 个位置；同时把本批 KV 追加成 kv 表第 win..win+n-1 行
        //
        // ★ 必须把写下去的行**读回来**再用，不能直接用 bs->kv 里的 fp32：
        //   缓存按 dtype（本机 I8）编码，逐 token 路径读到的永远是「量化→反量化」
        //   之后的值。直接用 fp32 会让每层差 1e-2 量级（实测 layer0 4.5e-2），
        //   而且 40 层会逐层放大。
        for (int32_t t = 0; t < n; ++t) {
            const float* kvt = bs->kv.data() + static_cast<int64_t>(t) * hd;
            const int64_t pos = pos0 + t;
            if (!cache->write_window(pos, kvt)) {
                if (error) *error = "批量 write_window 失败";
                return false;
            }
            float* dst =
                bs->kv_table.data() + static_cast<int64_t>(win + t) * hd;
            if (!cache->read_window(static_cast<int32_t>(pos % win), dst)) {
                if (error) *error = "批量 read_window 失败";
                return false;
            }
        }
    }
    attn_add(&block_profile().attn_write_ms, _t_write);


    // ---- 3. 压缩 latent 读一遍（原来每个 token 各读一遍）----
    const auto _t_c2 = attn_ts();
    int32_t n_read = 0;
    if (cplen_max > 0) {
        float* cbase =
            bs->kv_table.data() + static_cast<int64_t>(win + n) * hd;
        for (int32_t g = 0; g < cplen_max; ++g) {
            if (!cache->read_compress(g, cbase + static_cast<int64_t>(g) * hd)) {
                break;   // 后续组也没写过（与逐 token 路径的 break 一致）
            }
            ++n_read;
        }
    }
    attn_add(&block_profile().attn_comp_ms, _t_c2);


    // ---- 4. 构造每 token 的可见集合：滑窗快照 + 本批因果 + 压缩 ----
    //
    // 顺序（旧 -> 新）与逐 token 路径完全相同，这是逐位等价的前提。
    const int32_t total_kv = win + n + n_read;
    const int32_t base_c = win + n;   // 压缩 latent 在 kv 表里的起始行
    int32_t width_max = 0;
    for (int32_t t = 0; t < n; ++t) {
        int32_t* row =
            bs->idx.data() + static_cast<int64_t>(t) * bs->idx_stride;
        int32_t wr = 0;
        // a) 滑窗快照：丢掉最旧的 t+1 个位置（它们已滑出本 token 的窗口）
        for (int32_t i = 0; i < win; ++i) {
            row[wr++] = (i < t + 1) ? -1 : bs->snap[i];
        }
        // b) 本批 0..t —— 这就是因果掩码
        for (int32_t s = 0; s <= t; ++s) row[wr++] = win + s;
        // c) 压缩位置
        const int32_t clen = bs->clen[t];
        if (clen > 0) {
            const int32_t taken = (n_read < clen) ? n_read : clen;
            const int32_t cwid = bs->cwid[t];
            if (cwid > 0) {
                const int32_t* crow = bs->cidx.data() +
                                      static_cast<int64_t>(t) * bs->cidx_stride;
                for (int32_t i = 0; i < cwid; ++i) {
                    const int32_t ci = crow[i];
                    row[wr++] = (ci < 0 || ci >= taken) ? -1 : (base_c + ci);
                }
            } else if (taken > 0) {
                // 没有 indexer 结果：全部压缩位置都参与
                // （官方无 indexer 时 compress_idxs = arange(compress_len)）
                for (int32_t g = 0; g < taken; ++g) row[wr++] = base_c + g;
            }
        }
        // 行尾补 -1（sparse_attn_batch 按固定 stride 扫）
        for (int32_t i = wr; i < bs->idx_stride; ++i) row[i] = -1;
        if (wr > width_max) width_max = wr;
    }


    // ---- 5. 块注意力：n 个 query x 因果掩码，一趟遍历 kv 表 ----
    const auto _t_core = attn_ts();
    {
        const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        sparse_attn_batch(bs->q.data(), bs->kv_table.data(),
                          w.attn_sink.data(), bs->idx.data(), bs->idx_stride,
                          n, total_kv, nh, hd, width_max, softmax_scale,
                          bs->o.data(), bs->smax.data(), bs->ssum.data());
    }
    attn_add(&block_profile().attn_core_ms, _t_core);

    // A/B 用：核心输出的快照（后面会被逆 RoPE 与模拟量化改写）
    std::vector<float> ab_batch_o;
    if (!ab_ref.empty()) {
        ab_batch_o.assign(bs->o.begin(),
                          bs->o.begin() + static_cast<int64_t>(n) * qsr);
    }


    // ---- 6. 逆 RoPE（逐 token：角度依赖 pos）----
    const auto _t_rope2 = attn_ts();
    static const bool no_inv_rope =
        (std::getenv("DSV41_NO_INV_ROPE") != nullptr);
    if (!no_rope && !no_inv_rope) {
        for (int32_t t = 0; t < n; ++t) {
            float* ot = bs->o.data() + static_cast<int64_t>(t) * qsr;
            for (int32_t h = 0; h < nh; ++h) {
                rope_tail(ot + static_cast<int64_t>(h) * hd, hd,
                          p.rope_head_dim, pos0 + t, rtheta, true);
            }
        }
    }
    attn_add(&block_profile().attn_rope_ms, _t_rope2);


    // ---- 7. 输出投影：act_quant(o) -> wo_a（8 组）-> wo_b ----
    //
    // ★ 批量：n 个 token 共用同一份 wo 权重（都是 Q5_K），用 gemv_q5k_batched
    //   （x-batched：一份权重读一遍算 n 个 token）。
    //   原来逐 token 调 attn_out_proj：n=200 时 wo 占 ~300-350 ms/层，
    //   权重每个 token 都要重读一遍（52 MB × n）。
    //
    //   布局处理：
    //     * o 是 [n][qsr=32768]，wo_a 的第 g 组只吃 [t][g*4096 .. +4096)
    //       而 gemv_*_batched 要求 x 是 [n_tok][n_cols] 连续 ->
    //       先在 host 侧按 group-major 打包（[g][t][4096]）
    //     * 8 组的输出 [n][1024] 需要拼成 [n][8192]（wo_b 的输入）-> host 侧 interleave
    //     * 再一套 batched 跑 wo_b（5120 × 8192）
    //   逐位相同：gemv_q5k_batched 的每 (token,row) 累加次序与 gemv_q5k 一致。
    const auto _t_wo = attn_ts();
    bool wo_batch_done = false;
    {
        static const bool kNoWoBatch =
            (std::getenv("DSV41_NO_WO_BATCH") != nullptr);
        const int32_t ng = p.o_groups;
        const int32_t group_in = qsr / ng;
        const int32_t group_out = p.o_lora_rank;
        const int32_t no_out = ng * group_out;
        bool all_q5k = (ng > 0 && ng <= 8 && w.wo_b.gpu != nullptr &&
                        w.wo_b.type_id == 13 && w.wo_b.n_in == no_out &&
                        w.wo_b.n_out == dim);
        for (int32_t g = 0; g < ng && all_q5k; ++g) {
            if (w.wo_a_groups[g] == nullptr ||
                w.wo_a_groups[g]->type_id != 13) {
                all_q5k = false;
            }
        }
        if (!kNoWoBatch && n > 1 && all_q5k) {
            // act_quant：逐 token、逐组（与 attn_out_proj 里完全一致）
            if (std::getenv("DSV41_NO_ACTQ") == nullptr) {
                for (int32_t t = 0; t < n; ++t) {
                    for (int32_t g = 0; g < ng; ++g) {
                        act_quant_dequant_inplace(
                            bs->o.data() + static_cast<int64_t>(t) * qsr +
                                static_cast<int64_t>(g) * group_in,
                            group_in, /*block=*/32, /*round_scale=*/true);
                    }
                }
            }
            static float* d_xp = nullptr;
            static float* d_ya = nullptr;
            static float* d_oc = nullptr;
            static float* d_yb = nullptr;
            static size_t cap_xp = 0, cap_ya = 0, cap_oc = 0, cap_yb = 0;
            const size_t need_xp = static_cast<size_t>(n) * qsr;
            const size_t need_ya = static_cast<size_t>(n) * group_out;
            const size_t need_oc = static_cast<size_t>(n) * no_out;
            const size_t need_yb = static_cast<size_t>(n) * dim;
            bool alloc_ok = true;
            auto grow = [&](float** ptr, size_t* cap, size_t need) {
                if (*cap >= need) return;
                if (*ptr) (void)cudaFree(*ptr);
                *ptr = nullptr;
                *cap = 0;
                if (cudaMalloc(ptr, need * sizeof(float)) != cudaSuccess) {
                    alloc_ok = false;
                    return;
                }
                *cap = need;
            };
            grow(&d_xp, &cap_xp, need_xp);
            grow(&d_ya, &cap_ya, need_ya);
            grow(&d_oc, &cap_oc, need_oc);
            grow(&d_yb, &cap_yb, need_yb);

            if (alloc_ok) {
                std::vector<float> xpack(need_xp);
                for (int32_t g = 0; g < ng; ++g) {
                    for (int32_t t = 0; t < n; ++t) {
                        std::memcpy(
                            xpack.data() +
                                (static_cast<int64_t>(g) * n + t) * group_in,
                            bs->o.data() + static_cast<int64_t>(t) * qsr +
                                static_cast<int64_t>(g) * group_in,
                            static_cast<size_t>(group_in) * sizeof(float));
                    }
                }
                std::vector<float> h_ya(static_cast<size_t>(ng) * need_ya);
                cudaStream_t st = matvec_stream();
                bool ok = cudaMemcpyAsync(d_xp, xpack.data(),
                                          need_xp * sizeof(float),
                                          cudaMemcpyHostToDevice, st) ==
                          cudaSuccess;
                for (int32_t g = 0; g < ng && ok; ++g) {
                    ok = cuda::gemv_q5k_batched(
                             reinterpret_cast<const cuda::BlockQ5K*>(
                                 w.wo_a_groups[g]->device_ptr),
                             d_xp + static_cast<int64_t>(g) * n * group_in,
                             d_ya, group_out, group_in, n, st) == cudaSuccess &&
                         cudaMemcpyAsync(
                             h_ya.data() +
                                 static_cast<int64_t>(g) * need_ya,
                             d_ya, need_ya * sizeof(float),
                             cudaMemcpyDeviceToHost, st) == cudaSuccess;
                }
                if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
                if (ok) {
                    std::vector<float> oc(need_oc);
                    for (int32_t g = 0; g < ng; ++g) {
                        for (int32_t t = 0; t < n; ++t) {
                            std::memcpy(
                                oc.data() + static_cast<int64_t>(t) * no_out +
                                    static_cast<int64_t>(g) * group_out,
                                h_ya.data() +
                                    static_cast<int64_t>(g) * need_ya +
                                    static_cast<int64_t>(t) * group_out,
                                static_cast<size_t>(group_out) * sizeof(float));
                        }
                    }
                    ok = cudaMemcpyAsync(d_oc, oc.data(),
                                         need_oc * sizeof(float),
                                         cudaMemcpyHostToDevice, st) ==
                         cudaSuccess;
                    if (ok) {
                        ok = cuda::gemv_q5k_batched(
                                 reinterpret_cast<const cuda::BlockQ5K*>(
                                     w.wo_b.gpu->device_ptr),
                                 d_oc, d_yb, dim, no_out, n, st) ==
                             cudaSuccess;
                    }
                    std::vector<float> h_yb(need_yb);
                    if (ok) {
                        ok = cudaMemcpyAsync(h_yb.data(), d_yb,
                                             need_yb * sizeof(float),
                                             cudaMemcpyDeviceToHost, st) ==
                             cudaSuccess;
                    }
                    if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
                    if (ok) {
                        for (int32_t t = 0; t < n; ++t) {
                            std::memcpy(
                                toks[t].out,
                                h_yb.data() + static_cast<int64_t>(t) * dim,
                                static_cast<size_t>(dim) * sizeof(float));
                        }
                        wo_batch_done = true;
                    }
                }
            }
        }
    }
    if (!wo_batch_done) {
        for (int32_t t = 0; t < n; ++t) {
            float* ot = bs->o.data() + static_cast<int64_t>(t) * qsr;
            if (!attn_out_proj(w, p, ot, toks[t].ws, toks[t].out, _t_wo, error)) {
                return false;
            }
        }
    }
    attn_add(&block_profile().attn_wo_ms, _t_wo);


    // A/B：DSV41_ZERO_ATTN=1（与逐 token 路径一致）
    static const bool zero_attn =
        (std::getenv("DSV41_ZERO_ATTN") != nullptr);
    if (zero_attn) {
        for (int32_t t = 0; t < n; ++t) {
            for (int32_t i = 0; i < dim; ++i) toks[t].out[i] = 0.0f;
        }
    }

    // ---- A/B 结果：批量 vs 逐 token 的最大绝对差 ----
    if (!ab_ref.empty()) {
        double worst = 0.0;
        double refmax = 0.0;
        int32_t wt = -1, wi = -1;
        for (int32_t t = 0; t < n; ++t) {
            const float* got = toks[t].out;
            const float* ref = ab_ref.data() + static_cast<int64_t>(t) * dim;
            for (int32_t i = 0; i < dim; ++i) {
                const double d = std::fabs(static_cast<double>(got[i]) -
                                           static_cast<double>(ref[i]));
                if (d > worst) {
                    worst = d;
                    wt = t;
                    wi = i;
                }
                const double r = std::fabs(static_cast<double>(ref[i]));
                if (r > refmax) refmax = r;
            }
        }
        std::fprintf(stderr,
                     "[AB-A] layer=%d ratio=%d n=%d pos0=%lld "
                     "批量 vs 逐token 最大差 %.4e (tok=%d idx=%d) "
                     "参考绝对值最大 %.4f\n",
                     p.layer_id, p.compress_ratio, n, (long long)pos0, worst,
                     wt, wi, refmax);
        // 可见条目数（滑窗 + 本批 + 压缩）应当逐 token 相等
        int32_t cnt_bad = 0;
        for (int32_t t = 0; t < n; ++t) {
            const int32_t* row =
                bs->idx.data() + static_cast<int64_t>(t) * bs->idx_stride;
            int32_t cnt = 0;
            for (int32_t i = 0; i < bs->idx_stride; ++i) {
                if (row[i] >= 0) ++cnt;
            }
            if (cnt != ab_ref_cnt[static_cast<size_t>(t)]) {
                if (cnt_bad < 4) {
                    std::fprintf(stderr,
                                 "[AB-A]   tok=%d 可见条目数 批量=%d 逐token=%d\n",
                                 t, cnt, ab_ref_cnt[static_cast<size_t>(t)]);
                }
                ++cnt_bad;
            }
        }
        if (cnt_bad > 0) {
            std::fprintf(stderr, "[AB-A]   可见条目数不一致的 token 数 %d/%d\n",
                         cnt_bad, n);
        }
        std::fflush(stderr);
    }


    return true;
}

}  // namespace dsv41