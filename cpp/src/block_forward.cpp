// ============================================================================
// block_forward.cpp
// ============================================================================
#include "block_forward.hpp"

#include <chrono>

#include "csa2_compress.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>

namespace dsv41 {

BlockProfile& block_profile() {
    static BlockProfile p;
    return p;
}



namespace {

bool load_f32_vec(const GgufLoader& loader, const std::string& name,
                  std::vector<float>* dst) {
    QuantWeight t;
    if (!weight_by_name(loader, name, &t)) return false;
    const int64_t n = t.n_in * t.n_out;
    if (n <= 0) return false;
    dst->assign(static_cast<size_t>(n), 0.0f);

    // 逐行反量化。
    //
    // 原来只调 dequant_row(t, 0, dst->data())，而它的语义是
    // 「把第 0 行写到 dst 的前 n_in 个元素」。
    // 于是 n_in * n_out 的缓冲里只有前 n_in 个是真实值，其余全是 0。
    //
    // 对 hc_attn_fn / hc_ffn_fn（shape = 20480 x 24）来说，
    // mhc.cpp 的 compute_mixes 按 hc_fn + o * stream 访问 24 列，
    // 只有 o=0 是真实值，o=1..23 全读到 0。
    //
    // A/B 开关（诊断用）：DSV41_HC_FIX=both|attn|ffn|none
    // 用来确认是哪一路导致数值退化 —— 审查报告指出修复前
    // comb 近恒等（等价单路残差），修复后 4 副本互相稀释。
    const char* hc_fix = std::getenv("DSV41_HC_FIX");
    const std::string mode = (hc_fix != nullptr) ? hc_fix : "both";

    bool full = true;
    if (mode == "none") {
        full = false;
    } else if (mode == "attn") {
        full = (name.find("hc_attn_fn") != std::string::npos);
    } else if (mode == "ffn") {
        full = (name.find("hc_ffn_fn") != std::string::npos);
    }

    if (!full) {
        return dequant_row(t, 0, dst->data());
    }
    for (int64_t o = 0; o < t.n_out; ++o) {
        if (!dequant_row(t, o, dst->data() + o * t.n_in)) return false;
    }
    return true;
}

}  // namespace

bool load_block_weights(const GgufLoader& loader, int32_t layer_id,
                        BlockWeights* out, std::string* error,
                        GpuWeightStore* store) {
    if (!out) return false;
    const std::string p = "blk." + std::to_string(layer_id) + ".";
    std::string sub;

    if (!load_attn_weights(loader, layer_id, &out->attn, &sub, store)) {
        if (error) *error = sub;
        return false;
    }
    if (!load_moe_weights(loader, layer_id, &out->ffn, &sub, store)) {
        if (error) *error = sub;
        return false;
    }

    // ---- CSA2 压缩/索引权重 ----
    // 由调用方通过 compress_ratio / 角色位决定是否需要；
    // 这里先尝试加载，缺张量就标记为不可用，不报错。
    {
        const std::string cn = p + "attn_compressor_kv.weight";
        const std::string in = p + "indexer.attn_k.weight";
        const bool has_c = loader.find(cn) != nullptr;
        const bool has_i = loader.find(in) != nullptr;

        if (has_c) {
            CompressWeights cw;
            std::string ce;
            if (load_compress_weights(loader, layer_id, true, has_i, &cw, &ce)) {
                out->compress = cw;
                out->has_compressor = true;
                out->has_indexer = has_i;
            }
        }
    }

    if (!load_f32_vec(loader, p + "attn_norm.weight", &out->attn_norm)) {
        if (error) *error = p + "attn_norm.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "ffn_norm.weight", &out->ffn_norm)) {
        if (error) *error = p + "ffn_norm.weight";
        return false;
    }

    if (!load_f32_vec(loader, p + "hc_attn_fn.weight", &out->hc_attn_fn)) {
        if (error) *error = p + "hc_attn_fn.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "hc_attn_base.weight", &out->hc_attn_base)) {
        if (error) *error = p + "hc_attn_base.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "hc_attn_scale.weight", &out->hc_attn_scale)) {
        if (error) *error = p + "hc_attn_scale.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "hc_ffn_fn.weight", &out->hc_ffn_fn)) {
        if (error) *error = p + "hc_ffn_fn.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "hc_ffn_base.weight", &out->hc_ffn_base)) {
        if (error) *error = p + "hc_ffn_base.weight";
        return false;
    }
    if (!load_f32_vec(loader, p + "hc_ffn_scale.weight", &out->hc_ffn_scale)) {
        if (error) *error = p + "hc_ffn_scale.weight";
        return false;
    }

    return true;
}

void BlockWorkspace::reserve(const BlockParams& p, int64_t max_positions) {
    const size_t hc_dim = static_cast<size_t>(p.hc_mult) * p.dim;
    stream.resize(hc_dim);
    residual.resize(hc_dim);
    sub_in.resize(static_cast<size_t>(p.dim));
    sub_out.resize(static_cast<size_t>(p.dim));
    norm_out.resize(static_cast<size_t>(p.dim));
    pre_buf.resize(static_cast<size_t>(p.hc_mult));

    attn_ws.reserve(p.attn, p.dim);
    ffn_ws.reserve(p.ffn);

    // CSA2 压缩路径（index_head_dim 固定 128）
    const int64_t mp = (max_positions > 0) ? max_positions : 4096;
    index_head_dim = 128;
    index_k_positions = static_cast<int32_t>(mp);
    index_k_table.assign(static_cast<size_t>(mp) * index_head_dim, 0.0f);

    CompressParams cp;
    cp.dim = p.dim;
    cp.head_dim = p.attn.head_dim;
    cp.rope_head_dim = p.attn.rope_head_dim;
    cp.q_lora_rank = p.attn.q_lora_rank;
    cp.compress_ratio = (p.attn.compress_ratio > 0) ? p.attn.compress_ratio : 2;
    cp.norm_eps = p.attn.norm_eps;
    compress_ws.reserve(cp);
    index_ws.reserve(cp, mp);
}

void make_attn_compress_state(const BlockWeights& w, const BlockParams& p,
                              BlockWorkspace* ws, AttnCompressState* cst) {
    if (ws == nullptr || cst == nullptr || p.attn.compress_ratio <= 0) return;
    cst->compress_weights = w.has_compressor ? &w.compress : nullptr;
    cst->compress_ws = &ws->compress_ws;
    cst->index_ws = &ws->index_ws;
    cst->index_k_table = ws->index_k_table.data();
    cst->index_k_positions = ws->index_k_positions;
    cst->index_head_dim = ws->index_head_dim;
    cst->is_kv_source = w.has_compressor;
    cst->is_index_source = w.has_indexer;
    // 读层把指针换成 owner 层的表（由 transformer 传入）
    if (p.attn.index_source_table != nullptr) {
        cst->index_k_table = p.attn.index_source_table;
    }
    // 上层发布的 topk（非 index_source 层复用）
    if (ws->shared_topk_width > 0) {
        cst->shared_topk = &ws->shared_topk;
        cst->shared_topk_width = ws->shared_topk_width;
    }
}

bool block_forward_attn_in(const BlockWeights& w, const BlockParams& p,
                           float* stream, const float* pre_mix,
                           BlockWorkspace* ws, std::string* error) {
    if (!w.valid() || !stream || !pre_mix || !ws) {
        if (error) *error = "block_forward_attn_in 参数为空";
        return false;
    }

    ws->reserve(p);

    const int32_t hc = p.hc_mult;
    const int32_t dim = p.dim;
    const size_t hcdim = static_cast<size_t>(hc) * dim;

    MhcConfig mcfg;
    mcfg.hc_mult = hc;
    mcfg.sinkhorn_iters = p.sinkhorn_iters;
    mcfg.eps = p.hc_eps;
    mcfg.norm_eps = p.norm_eps;

    // ================= attention 子层 =================

    // residual = x
    std::memcpy(ws->residual.data(), stream, hcdim * sizeof(float));

    // attn 的三个系数
    {
        std::vector<float> mixes(static_cast<size_t>(mcfg.mix_size()), 0.0f);
        { auto _t = std::chrono::steady_clock::now();
        compute_mixes(stream, hc, dim, w.hc_attn_fn.data(), p.norm_eps,
                      mixes.data());
          block_profile().mix_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }
        // dump mixes（split_sinkhorn 之前的原始值，未饱和，适合做数值对照）
        if (const char* mp = std::getenv("DSV41_DUMP_MHC")) {
            static int d0 = 0;
            if (d0 < 4) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "_L%02d", d0);
                ++d0;
                const std::string pre = std::string(mp) + tag;
                auto wr = [](const std::string& path, const void* data,
                             size_t bytes) {
                    FILE* f = std::fopen(path.c_str(), "wb");
                    if (f) { std::fwrite(data, 1, bytes, f); std::fclose(f); }
                };
                wr(pre + "_mixes_attn.bin", mixes.data(),
                   static_cast<size_t>(mcfg.mix_size()) * sizeof(float));
                wr(pre + "_stream_in.bin", stream,
                   static_cast<size_t>(hc * dim) * sizeof(float));
                wr(pre + "_hc_pre.bin", pre_mix,
                   static_cast<size_t>(hc) * sizeof(float));
                std::fprintf(stderr, "[MHC-DUMP] %s mixes_attn 已写\n", tag);
            }
        }
        { auto _t = std::chrono::steady_clock::now();
        split_sinkhorn(mixes.data(), w.hc_attn_scale.data(),
                       w.hc_attn_base.data(), mcfg, &ws->attn_coeffs);
          block_profile().sinkhorn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }
    }

    // dump attn 的 post/comb（在 mixes 之后、hc_pre 之前）
    if (const char* mp = std::getenv("DSV41_DUMP_MHC")) {
        static int d1 = 0;
        if (d1 < 4) {
            char tag[64];
            std::snprintf(tag, sizeof(tag), "_L%02d", d1);
            ++d1;
            const std::string pre = std::string(mp) + tag;
            auto wr = [](const std::string& path, const void* data,
                         size_t bytes) {
                FILE* f = std::fopen(path.c_str(), "wb");
                if (f) { std::fwrite(data, 1, bytes, f); std::fclose(f); }
            };
            wr(pre + "_attn_post.bin", ws->attn_coeffs.post.data(),
               static_cast<size_t>(hc) * sizeof(float));
            wr(pre + "_attn_comb.bin", ws->attn_coeffs.comb.data(),
               static_cast<size_t>(hc * hc) * sizeof(float));
        }
    }

    // x = hc_pre(x, pre_mix)   ← 用上一层给的 pre_mix
    { auto _t = std::chrono::steady_clock::now();
    hc_pre(stream, hc, dim, pre_mix, ws->sub_in.data());
      block_profile().hc_pre_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }

    // x = attn_norm(x)
    { auto _t = std::chrono::steady_clock::now();
    rms_norm(ws->sub_in.data(), w.attn_norm.data(), ws->norm_out.data(), dim,
             p.norm_eps);
      block_profile().norm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }

    // 到这里 ws->norm_out 就是 attention 的输入（长度 dim）。
    return true;
}

bool block_forward_attn_out(const BlockWeights& w, const BlockParams& p,
                            float* stream, BlockWorkspace* ws,
                            std::string* error) {
    if (!w.valid() || !stream || !ws) {
        if (error) *error = "block_forward_attn_out 参数为空";
        return false;
    }

    const int32_t hc = p.hc_mult;
    const int32_t dim = p.dim;
    const size_t hcdim = static_cast<size_t>(hc) * dim;

    MhcConfig mcfg;
    mcfg.hc_mult = hc;
    mcfg.sinkhorn_iters = p.sinkhorn_iters;
    mcfg.eps = p.hc_eps;
    mcfg.norm_eps = p.norm_eps;

    // x = hc_post(x, residual, attn_post, attn_comb)   —— 消费 ws->sub_out
    { auto _t = std::chrono::steady_clock::now();
    hc_post(ws->sub_out.data(), ws->residual.data(), hc, dim,
            ws->attn_coeffs.post.data(), ws->attn_coeffs.comb.data(),
            stream);
      block_profile().hc_post_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }

    // ================= FFN 子层 =================

    std::memcpy(ws->residual.data(), stream, hcdim * sizeof(float));

    // ffn 的三个系数
    {
        std::vector<float> mixes(static_cast<size_t>(mcfg.mix_size()), 0.0f);
        { auto _t = std::chrono::steady_clock::now();
        compute_mixes(stream, hc, dim, w.hc_ffn_fn.data(), p.norm_eps,
                      mixes.data());
          block_profile().mix_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }
        { auto _t = std::chrono::steady_clock::now();
        split_sinkhorn(mixes.data(), w.hc_ffn_scale.data(),
                       w.hc_ffn_base.data(), mcfg, &ws->ffn_coeffs);
          block_profile().sinkhorn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }
    }

    // x = hc_pre(x, attn_pre)   ← 用**本层 attention** 的 pre
    { auto _t = std::chrono::steady_clock::now();
    hc_pre(stream, hc, dim, ws->attn_coeffs.pre.data(), ws->sub_in.data());
      block_profile().hc_pre_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }

    // x = ffn_norm(x)
    { auto _t = std::chrono::steady_clock::now();
    rms_norm(ws->sub_in.data(), w.ffn_norm.data(), ws->norm_out.data(), dim,
             p.norm_eps);
      block_profile().norm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count(); }

    // ---- 到 ffn_norm 为止；MoE 留给批量路径 ----
    return true;
}

bool block_forward_pre_moe(const BlockWeights& w, const BlockParams& p,
                         float* stream, const float* pre_mix,
                         float* pre_mix_out, int64_t pos, LayerKvCache* cache,
                         BlockWorkspace* ws, std::string* error) {
    (void)pre_mix_out;
    // 前半：到 attn_norm 为止（ws->norm_out 即 attention 输入）
    if (!block_forward_attn_in(w, p, stream, pre_mix, ws, error)) return false;

    // 只有 ratio > 0 的层才需要压缩状态。
    //
    // 所有 ratio > 0 的层都要传 cst。
    //
    // 原来还要求 w.has_compressor，但那是只有 own_k 层（2/8/14/20）才有的。
    // 读层 24/28/32/36 因此整块跳过，indexer 从不运行 ——
    // 而官方是每层都跑 indexer，只是读层复用 owner 层的 index_k_table。
    // 见参照引擎 docs/1017-changes.md（source_layer_of 静态映射）。
    AttnCompressState cst;
    make_attn_compress_state(w, p, ws, &cst);
    AttnCompressState* cptr = (p.attn.compress_ratio > 0) ? &cst : nullptr;

    {
        bool attn_ok = false;
        auto _t = std::chrono::steady_clock::now();
        attn_ok = attn_forward_token(w.attn, p.attn, ws->norm_out.data(), pos,
                                     cache, &ws->attn_ws, ws->sub_out.data(),
                                     error, cptr);
        block_profile().attn_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - _t).count();
        if (!attn_ok) return false;
    }

    // 本层产出的 topk 供后续层复用（layer_pipeline 的 SharedAttnState 语义）
    if (cptr && cptr->out_topk_width > 0) {
        ws->shared_topk = cptr->out_topk;
        ws->shared_topk_width = cptr->out_topk_width;
    }

    // 后半：hc_post(attn) + FFN 前半（到 ffn_norm 为止）
    return block_forward_attn_out(w, p, stream, ws, error);
}


bool block_forward_post_moe(const BlockWeights& w, const BlockParams& p,
                         float* stream, const float* pre_mix,
                         float* pre_mix_out, int64_t pos, LayerKvCache* cache,
                         BlockWorkspace* ws, std::string* error) {
    const int32_t hc = p.hc_mult;
    const int32_t dim = p.dim;
    (void)hc;
    // A/B：DSV41_ZERO_FFN=1 时把 FFN 输出置零。
    // 与 attention_forward.cpp 的 DSV41_ZERO_ATTN 配对使用，用来隔离
    // 「质量问题出在 attention 还是 FFN」。
    if (std::getenv("DSV41_ZERO_FFN") != nullptr) {
        for (int32_t i = 0; i < dim; ++i) {
            ws->sub_out[static_cast<size_t>(i)] = 0.0f;
        }
    }
        //
    // ---- [FFN-DELTA] 确认 FFN 输出是否真的进入残差流 ----
    if (std::getenv("DSV41_FFN_DELTA") != nullptr) {
        static int fd_cnt = 0;
        if (fd_cnt < 6) {
            ++fd_cnt;
            auto rms_of = [](const float* v, int32_t n) {
                double s = 0.0;
                for (int32_t i = 0; i < n; ++i) {
                    s += static_cast<double>(v[i]) * v[i];
                }
                return static_cast<float>(std::sqrt(s / n));
            };
            const float sub_rms = rms_of(ws->sub_out.data(), dim);

            // post[j] * sub_out 的 rms（对每个副本）
            std::fprintf(stderr, "[FFN-DELTA] call#%d sub_rms=%.4f\n", fd_cnt,
                         sub_rms);
            for (int32_t j = 0; j < hc; ++j) {
                const float pj = ws->ffn_coeffs.post[static_cast<size_t>(j)];
                // comb @ residual 的第 j 行
                double acc = 0.0;
                for (int32_t k = 0; k < hc; ++k) {
                    const float c =
                        ws->ffn_coeffs.comb[static_cast<size_t>(j * hc + k)];
                    acc += static_cast<double>(c) * c;
                }
                std::fprintf(stderr,
                             "  hc%d post=%+.6f  post*sub_rms=%.6f  ||comb_row||=%.4f\n",
                             j, pj, std::fabs(pj) * sub_rms,
                             std::sqrt(acc));
            }
        }
    }

    // x = hc_post(x, residual, ffn_post, ffn_comb)
    hc_post(ws->sub_out.data(), ws->residual.data(), hc, dim,
            ws->ffn_coeffs.post.data(), ws->ffn_coeffs.comb.data(), stream);

    // 返回 ffn_pre 给下一层的 attention 用
    std::memcpy(pre_mix_out, ws->ffn_coeffs.pre.data(),
                static_cast<size_t>(hc) * sizeof(float));
    return true;
}

bool block_forward_token(const BlockWeights& w, const BlockParams& p,
                         float* stream, const float* pre_mix,
                         float* pre_mix_out, int64_t pos, LayerKvCache* cache,
                         BlockWorkspace* ws, std::string* error) {
    if (!block_forward_pre_moe(w, p, stream, pre_mix, pre_mix_out,
                                pos, cache, ws, error)) {
        return false;
    }
    {
        auto _t = std::chrono::steady_clock::now();
        const bool moe_ok = moe_forward_token(
            w.ffn, p.ffn, ws->norm_out.data(), &ws->ffn_ws,
            ws->sub_out.data(), error);
        block_profile().moe_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - _t).count();
        if (!moe_ok) return false;
    }
    return block_forward_post_moe(w, p, stream, pre_mix, pre_mix_out,
                                  pos, cache, ws, error);
}


}  // namespace dsv41
