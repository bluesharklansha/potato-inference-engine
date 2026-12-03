// ============================================================================
// engram_forward.cpp
// ============================================================================
#include "engram_forward.hpp"

#include "dequant.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dsv41 {

namespace {

bool load_f32_vec(const GgufLoader& loader, const std::string& name,
                  std::vector<float>* dst) {
    QuantWeight t;
    if (!weight_by_name(loader, name, &t)) return false;
    const int64_t n = t.n_in * t.n_out;
    if (n <= 0) return false;
    dst->assign(static_cast<size_t>(n), 0.0f);

    // ★ 必须解**全部行**，不能只解第 0 行。
    //
    // dequant_row(t, 0, ...) 只写 n_in 个 float。
    // 对一维张量（norm 权重：n_in = len, n_out = 1）恰好够，
    // 但对二维张量（如 engram_gate (5120,4)，n_in=5120, n_out=4）
    // 会留下 3/4 的缓冲区未初始化（全 0）。
    //
    // 这个 bug 曾让 engram 的 gate 只有第 0 个 hc 副本有值，
    // 其余三个副本 gate 恒为 0.5，无条件把 value 注入残差流，
    // 导致 logits 相对偏差 3.29（engram 完全覆盖模型输出）。
    if (t.n_out == 1) {
        return dequant_row(t, 0, dst->data());
    }

    // 多维：一次性按类型反量化整张量
    const int64_t elem = t.n_in * t.n_out;
    if (!dequant_compatible(t.type_id, static_cast<int32_t>(t.n_in))) {
        // 行内块大小不兼容时逐行兜底
        for (int64_t r = 0; r < t.n_out; ++r) {
            if (!dequant_row(t, r, dst->data() + r * t.n_in)) return false;
        }
        return true;
    }

    // 连续布局：整块反量化即可（行之间没有填充）
    const int64_t rb = t.row_bytes();
    if (rb <= 0) return false;
    if (rb * t.n_out != t.total_bytes()) {
        for (int64_t r = 0; r < t.n_out; ++r) {
            if (!dequant_row(t, r, dst->data() + r * t.n_in)) return false;
        }
        return true;
    }

    return dequant_by_type(t.type_id, t.data, dst->data(),
                           static_cast<int32_t>(elem));
}

}  // namespace

bool load_engram_weights(const GgufLoader& loader, int32_t layer_id,
                         EngramWeights* out, std::string* error,
                         GpuWeightStore* store) {
    if (!out) return false;
    const std::string p = "blk." + std::to_string(layer_id) + ".";
    // 主权重：新布局叫 engram_wkv，旧布局叫 engram_kv（形状相同 [6144,25600]）
    std::string kv_name = p + "engram_wkv.weight";
    const bool new_layout = (loader.find(kv_name) != nullptr);
    if (!new_layout) {
        kv_name = p + "engram_kv.weight";
    }
    const std::string gate_name = p + "engram_gate.weight";

    out->layer_id = layer_id;
    out->gate.clear();
    out->q_weight.clear();
    out->k_weight.clear();

    const bool diag = (std::getenv("DSV41_ENGRAM_LOAD_DIAG") != nullptr);

    // 该层没有 engram 时静默返回 false（实测只有层 1 和 14 有）
    if (!loader.find(kv_name)) {
        if (diag) {
            std::fprintf(stderr, "[ELOAD] layer=%d 无 %s\n", layer_id,
                         kv_name.c_str());
        }
        return false;
    }

    // 实测形状：engram_kv (6144, 25600) Q6_K；engram_gate (5120, 4) F32
    if (!weight_by_name(loader, kv_name, &out->wkv)) {
        if (error) *error = kv_name + " 读取失败";
        if (diag) {
            std::fprintf(stderr, "[ELOAD] layer=%d weight_by_name(%s) 失败\n",
                         layer_id, kv_name.c_str());
        }
        return false;
    }
    if (!load_f32_vec(loader, gate_name, &out->gate)) {
        // 新布局没有 engram_gate —— 用 engram_k * engram_q 相乘得到同一语义的 gate。
        // 官方 model.py:356 `weight = self.q_weight.float() * self.k_weight.float()`
        // 注释明写 "only ever used as a product"，所以直接乘。
        std::vector<float> qw;
        std::vector<float> kw;
        const bool ok_q = load_f32_vec(loader, p + "engram_q.weight", &qw);
        const bool ok_k = load_f32_vec(loader, p + "engram_k.weight", &kw);
        if (ok_q && ok_k && qw.size() == kw.size() && !qw.empty()) {
            out->gate.assign(qw.size(), 0.0f);
            for (size_t i = 0; i < qw.size(); ++i) {
                out->gate[i] = qw[i] * kw[i];
            }
            if (diag) {
                std::fprintf(stderr,
                             "[ELOAD] layer=%d gate 由 engram_k * engram_q 合成"
                             "（%zu 个值）\n",
                             layer_id, out->gate.size());
            }
        } else {
            if (error) {
                *error = gate_name + " 与 engram_k/engram_q 都不可用";
            }
            if (diag) {
                std::fprintf(stderr,
                             "[ELOAD] layer=%d gate 全部缺失"
                             "(gate=%d q=%d k=%d)\n",
                             layer_id, (int)!out->gate.empty(), (int)ok_q,
                             (int)ok_k);
            }
            return false;
        }
    }

    if (diag) {
        std::fprintf(stderr,
                     "[ELOAD] layer=%d OK  wkv(n_in=%lld n_out=%lld type=%d) "
                     "gate.size()=%zu\n",
                     layer_id, (long long)out->wkv.n_in,
                     (long long)out->wkv.n_out, out->wkv.type_id,
                     out->gate.size());
    }

    // 官方 q_weight / k_weight 只以乘积出现，GGUF 已折叠成一个 gate。
    // 两份都指向同一份数据，保持下游算式不变。
    out->q_weight = out->gate;
    out->k_weight = out->gate;

    // wkv 是 Q6_K (6144 -> 25600)，单层 126 MB。
    // 实测 CPU 逐行反量化要 487 ms/次，两层每 token 近 1 秒。
    // 走 GPU 后只需一次 GEMV。
    if (store && store->ready()) {
        if (const GpuTensor* g = store->ensure(loader, kv_name, nullptr)) {
            out->wkv.gpu = g;
        }
    }
    return true;
}

void EngramWorkspace::reserve(const EngramParams& p) {
    const int32_t nh = p.n_hash_cols();
    embed_buf.assign(static_cast<size_t>(nh) * p.head_dim, 0.0f);
    flat_embed.assign(static_cast<size_t>(nh) * p.head_dim, 0.0f);
    kv.assign(static_cast<size_t>(p.wkv_out()), 0.0f);
    row_buf.assign(static_cast<size_t>(std::max(p.wkv_in(), p.wkv_out())), 0.0f);
    hash_ids.assign(static_cast<size_t>(nh), 0);
}

bool engram_inject_token(const EngramWeights& w, const EngramParams& p,
                         float* stream, const EngramHasher& hasher,
                         EngramCache* cache, const int32_t* tokens, int64_t pos,
                         EngramWorkspace* ws, std::string* error) {
    // 没有 engram 权重或没有缓存时，静默跳过（不是错误）
    if (!w.valid() || !cache || !cache->ready()) {
        static int skip[64] = {0};
        const int32_t sl = w.layer_id;
        if (std::getenv("DSV41_ENGRAM_STATS") && sl >= 0 && sl < 64 &&
            skip[sl] < 2) {
            std::fprintf(stderr,
                         "[ESKIP] layer=%d valid=%d cache=%d ready=%d pos=%lld\n",
                         sl, (int)w.valid(), (int)(cache != nullptr),
                         (int)(cache ? cache->ready() : -1), (long long)pos);
            ++skip[sl];
        }
        return false;
    }
    if (!stream || !tokens || !ws) return false;

    // 分段进度点（DSV41_PF_TRACE=1）：engram 在双卡 + S2 并集之后会挂住，
    // 需要知道停在哪一段。默认零开销。
    static const bool kTr = std::getenv("DSV41_PF_TRACE") != nullptr;
    auto tr = [&](const char* s) {
        if (!kTr) return;
        std::fprintf(stderr, "[PF] engram L%d pos=%lld %s\n", w.layer_id,
                     static_cast<long long>(pos), s);
        std::fflush(stderr);
    };
    tr("0 enter");

    // 注意：这里**不能**调 ws->reserve(p)。
    //
    // reserve() 会对 5 个 vector 做 assign（约 20 万个 float 的 memset），
    // 每次 token 每次 engram 层都要跑一遍，是纯开销。
    // transformer.cpp 的 load() 里已经 reserve 过，尺寸不会变。
    //
    // 更重要的是：reserve 会把 hash_ids / kv 清 0。如果将来有人在
    // 「算完之后、读之前」调用它，会静默破坏状态。曾经就因为这个
    // 让人误判成「engram 数值差 10 倍」。
    //
    // 调用方保证 ws 已由 Transformer::load 里的 engram_ws_.reserve() 初始化。

    const int32_t nh = p.n_hash_cols();
    const int32_t hd = p.head_dim;

    // 尺寸自检：任何一项不满足都会越界写，导致 0xC0000005。
    // 曾经删掉 ws->reserve() 后 engram_ws_ 尺寸为 0，
    // 层 1 侥幸没崩（写到别处内存），层 14 直接段错误。
    {
        const bool bad =
            static_cast<int32_t>(ws->hash_ids.size()) < nh ||
            static_cast<int32_t>(ws->embed_buf.size()) < nh * hd ||
            static_cast<int32_t>(ws->flat_embed.size()) < nh * hd ||
            static_cast<int32_t>(ws->kv.size()) < p.wkv_out() ||
            static_cast<int32_t>(ws->row_buf.size()) < p.wkv_in();
        if (bad) {
            if (error) *error = "engram workspace 未初始化或尺寸不足";
            std::fprintf(stderr,
                         "[EASSERT] layer=%d FAIL nh=%d hd=%d "
                         "hash=%llu embed=%llu flat=%llu kv=%llu/need%d "
                         "row=%llu/need%d\n",
                         w.layer_id, nh, hd,
                         (unsigned long long)ws->hash_ids.size(),
                         (unsigned long long)ws->embed_buf.size(),
                         (unsigned long long)ws->flat_embed.size(),
                         (unsigned long long)ws->kv.size(), p.wkv_out(),
                         (unsigned long long)ws->row_buf.size(), p.wkv_in());
            return false;
        }
    }

    // ---- 1. 计算 hash_ids ----
    // hasher.hash_at 需要「已映射的压缩 token 序列」，
    // 调用方传进来的 tokens 已经是映射后的。
    hasher.hash_at(tokens, static_cast<int32_t>(pos), w.layer_id,
                   ws->hash_ids.data());
    tr("1 hash 完成");

    // ---- 2. 逐行查表 + 反量化 ----
    for (int32_t i = 0; i < nh; ++i) {
        const int64_t row = ws->hash_ids[static_cast<size_t>(i)];
        const uint8_t* src = cache->row(row);
        if (!src) {
            // 越界行：填 0，保持形状
            std::memset(ws->embed_buf.data() + static_cast<int64_t>(i) * hd, 0,
                        static_cast<size_t>(hd) * sizeof(float));
            continue;
        }
        dequant_iq4nl_row(src, ws->embed_buf.data() + static_cast<int64_t>(i) * hd,
                          hd);
    }

    // ---- 3. 展平后过 wkv ----
    std::memcpy(ws->flat_embed.data(), ws->embed_buf.data(),
                static_cast<size_t>(nh) * hd * sizeof(float));
    tr("2 查表完成，wkv begin");

    if (!matvec_quant(w.wkv, ws->flat_embed.data(), ws->kv.data(),
                      &ws->row_buf)) {
        if (error) *error = "engram wkv 失败";
        return false;
    }
    tr("3 wkv end");

    // ---- 4. 拆 key / value ----
    const int32_t hc = p.hc_mult;
    const int32_t dim = p.dim;
    const float* key_all = ws->kv.data();                    // hc_mult * dim
    const float* value = ws->kv.data() + hc * dim;           // dim

    // ---- 5. 逐 (hc 副本) 算门控并注入 ----
    //
    // rstd 的两个 mean 都沿 dim，绝不是跨副本联合。
    // gate = sigmoid(copysign(sqrt(|dot|).clamp_min(clamp), dot))
    const float dim_scale = 1.0f / std::sqrt(static_cast<float>(dim));

    for (int32_t c = 0; c < hc; ++c) {
        float* xc = stream + static_cast<int64_t>(c) * dim;
        const float* kc = key_all + static_cast<int64_t>(c) * dim;
        // GGUF 的 engram_gate 已经是 q*k 的乘积，用一个就够
        const float* qw = w.gate.data() + static_cast<int64_t>(c) * dim;

        // 两个 RMS（沿 dim）
        double sx = 0.0, sk = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            sx += static_cast<double>(xc[d]) * xc[d];
            sk += static_cast<double>(kc[d]) * kc[d];
        }
        const float mx = static_cast<float>(sx / dim);
        const float mk = static_cast<float>(sk / dim);
        const float rstd =
            1.0f / std::sqrt(mx + p.norm_eps) * (1.0f / std::sqrt(mk + p.norm_eps));

        // 加权点积
        //
        // 官方 model.py 是 weight = q_weight * k_weight，两者只以乘积出现。
        // GGUF 已经把乘积折叠进单个 engram_gate 张量，
        // 所以这里**只能乘一次**。
        //
        // 早期版本把 gate 同时填给 q_weight 和 k_weight，等于平方，
        // 实测使 logits 相对偏差达到 3.29（engram 完全覆盖了模型输出）。
        double dot = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            dot += static_cast<double>(xc[d]) * qw[d] * kc[d];
        }
        const float dotf = static_cast<float>(dot) * rstd * dim_scale;

        // 带符号平方根 + clamp
        const float mag = std::fabs(dotf);
        const float clamped = (mag < p.clamp_value) ? p.clamp_value : mag;
        const float root = std::sqrt(clamped);
        const float signed_root = (dotf >= 0.0f) ? root : -root;
        const float gate = 1.0f / (1.0f + std::exp(-signed_root));

        if (std::getenv("DSV41_ENGRAM_STATS") != nullptr) {
            // 按层计数，不是全局计数。
            //
            // 原来用 static int dbg 跨层共享，前 4 次打印完就永久静默。
            // 后果：层 14 一行都没打印，而层 1 打印了 4 行，
            // 于是有人拿层 1 的数字去和层 14 的离线结果比，
            // 得出「key RMS 差 10 倍」的错误结论。
            //
            // 现在每层各打印 4 行，且带 layer/pos/hash0，
            // 一眼就能看出是哪个 hash 集合。
            static int dbg[64] = {0};
            const int32_t li = w.layer_id;
            if (li >= 0 && li < 64 && dbg[li] < 4) {
                double sx = 0.0, sk = 0.0, sv = 0.0;
                for (int32_t d = 0; d < dim; ++d) {
                    sx += static_cast<double>(xc[d]) * xc[d];
                    sk += static_cast<double>(kc[d]) * kc[d];
                    sv += static_cast<double>(value[d]) * value[d];
                }
                std::fprintf(stderr,
                             "[ENG] layer=%d pos=%lld hc=%d hash0=%lld "
                             "x_rms=%.4f k_rms=%.4f v_rms=%.4f "
                             "dot=%.6f gate=%.6f\n",
                             li, (long long)pos, (int)c,
                             (long long)ws->hash_ids[0], std::sqrt(sx / dim),
                             std::sqrt(sk / dim), std::sqrt(sv / dim), dotf,
                             gate);
                ++dbg[li];
            }
        }

        // 注入：x += scale * gate * value（value 在所有副本间共享）
        const float eff = p.inject_scale * gate;
        if (eff != 0.0f) {
            for (int32_t d = 0; d < dim; ++d) {
                xc[d] += eff * value[d];
            }
        }
    }
    tr("4 门控注入完成");

    return true;
}

}  // namespace dsv41