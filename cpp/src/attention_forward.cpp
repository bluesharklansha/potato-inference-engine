// ============================================================================
// attention_forward.cpp
// ============================================================================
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

#include <cmath>
#include <vector>
#include <cstring>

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
    if (std::getenv("DSV41_DUMP_ATTN") != nullptr) {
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
        if (std::getenv("DSV41_NO_ROPE") != nullptr) continue;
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

    if (std::getenv("DSV41_NO_ROPE") == nullptr)
    rope_tail(ws->kv.data(), p.head_dim, p.rope_head_dim, pos,
              p.compress_ratio > 0 ? p.compress_rope_theta : p.rope_theta,
              false);
    attn_add(&block_profile().attn_kv_ms, _t_kv);

    if (std::getenv("DSV41_ATTN_STATS") != nullptr) {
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
    if (std::getenv("DSV41_NO_ACTQ") == nullptr) {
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
    // 顺序很重要：
    //   a) compressor 产出 latent（仅 kv_source 层）
    //   b) indexer 用 **未旋转** 的 latent 生成 index key
    //   c) latent 加 RoPE 后写入压缩缓存
    //   d) indexer 打分为每个 query 选压缩位置
    //
    // 官方注释：latent 必须在加 RoPE 之前给 indexer。
    int64_t compress_used = 0;
    std::vector<int32_t> compress_idxs;
    int32_t compress_idx_width = 0;

    const auto _t_comp = attn_ts();
    if (comp && p.compress_ratio > 0) {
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
                        // 原来传 p.rope_theta=10000 是错的，应为 160000。
                        write_index_key(iws, comp->index_k_table,
                                        comp->index_k_positions,
                                        cp.index_head_dim, p.rope_head_dim,
                                        grp, grope, p.compress_rope_theta);
                    }
                }
                // latent 的 fp4 模拟量化（官方 model.py:761）
                //
                // 官方顺序：
                //   fp4_act_quant(latent, 16, True, scale_dtype=e4m3)
                //   apply_rotary_emb(latent[..., -rd:], freqs)
                //   compress_kv_cache[...] = latent
                //
                // 即先量化-反量化，再加 RoPE，再写缓存。
                // 注意：indexer 用的是**未量化未旋转**的 latent，
                // 所以这一步必须在 indexer 之后、写缓存之前。
                // 官方 model.py:759-761 的顺序：apply_rotary_emb -> fp4_act_quant
                // -> 写缓存。两步现在都在 write_compress_latent 内部按官方顺序
                // 完成（fp4_after_rope=true）。indexer 用的是**未量化未旋转**的
                // latent，所以这两步必须在 indexer 之后。

                // latent 加 RoPE 写入缓存
                const int64_t grp = pos / p.compress_ratio;
                // 同上：RoPE 位置是 pos+1-ratio（官方 model.py:542），不是 grp。
                const int64_t grope = pos + 1 - p.compress_ratio;
                write_compress_latent(cache, latent, p.head_dim,
                                      p.rope_head_dim, grp, grope,
                                      p.compress_rope_theta,
                                      /*fp4_after_rope=*/true);
            }
        }

        compress_used = compress_len;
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
                compress_idxs = tk;
                compress_idx_width = tw;
            }
        } else if (comp->shared_topk && comp->shared_topk_width > 0) {
            // 非 index_source 层复用上游结果
            compress_idxs = *comp->shared_topk;
            compress_idx_width = comp->shared_topk_width;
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
    if (const char* dp = std::getenv("DSV41_DUMP_ATTN")) {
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
    if (std::getenv("DSV41_NO_INV_ROPE") == nullptr) {
        if (std::getenv("DSV41_NO_ROPE") == nullptr) {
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

    // ---- 9b. attention 输出的模拟量化（官方 model.py:787）----
    //
    // act_quant(o, fp8_block_size, scale_fmt, scale_dtype, True)
    // 在 wo_a 的 einsum 之前把 o 过一遍 e4m3 舍入。
    // 官方注释：「convert.py dequantizes it to bf16; quantize/dequantize o
    // before einsum」。
    if (std::getenv("DSV41_NO_ACTQ") == nullptr) {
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
            act_quant_dequant_inplace(
                ws->o.data() + static_cast<int64_t>(g) * group_len,
                group_len, /*block=*/32, /*round_scale=*/true);
        }
    }

    // ---- 10. wo_a：8 组块对角 ----
    //
    // attn_output_a 形状 (4096, 8192)：
    //   in = 4096 = o_groups(8) * (n_heads/o_groups=8) * head_dim(512) / ?
    //   实际每组输入 8 头 x 512 = 4096，输出 1024
    //   张量布局：dims[0]=4096 是组内输入，dims[1]=8192 是 8 组 x 1024
    //
    // 所以第 g 组的权重是 wo_a.data 中 offset = g * 1024 行、每行 4096 个元素。
    // 用 QuantWeight 的 n_in/n_out 无法直接表达，这里手工按组切。
    const int32_t heads_per_group = p.n_heads / p.o_groups;
    const int32_t group_in = heads_per_group * p.head_dim;   // 4096
    const int32_t group_out = p.o_lora_rank;                 // 1024

    const int64_t rb = w.wo_a.row_bytes();
    // 同时检查 n_in 和 n_out。
    // 只检查 n_in 的话，如果 n_out 意外是 65536（3D 分支把 shape[2] 乘进去），
    // 这个检查拦不住，后面按 group_out 切就会越界。
    const int32_t expect_out = p.o_groups * p.o_lora_rank;   // 8 * 1024 = 8192
    if (rb <= 0 || w.wo_a.n_in != group_in ||
        w.wo_a.n_out != expect_out) {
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
            xp[static_cast<size_t>(g)] =
                ws->o.data() + static_cast<int64_t>(g) * group_in;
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
        const float* gin = ws->o.data() +
                           static_cast<int64_t>(g) * group_in;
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

    // ---- 11. wo_b：8192 -> 5120 ----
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
        const double wo_all_ms =
            std::chrono::duration<double, std::milli>(_t2 - _t_wo).count();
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

    attn_add(&block_profile().attn_wo_ms, _t_wo);

    // A/B：DSV41_ZERO_ATTN=1 时把 attention 输出置零，
    // 用来判断 attention 到底贡献了多少（如果置零后 logits 几乎不变，说明它没起作用）
    if (std::getenv("DSV41_ZERO_ATTN") != nullptr) {
        for (int32_t i = 0; i < dim; ++i) out[i] = 0.0f;
    }

    return true;
}

}  // namespace dsv41