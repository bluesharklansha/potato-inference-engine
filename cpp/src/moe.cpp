// ============================================================================
// moe.cpp
// ============================================================================
#include "moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>

namespace dsv41 {

float sqrtsoftplus(float x) {
    // softplus 的数值稳定形式：
    //   log(1 + exp(x)) = max(x,0) + log1p(exp(-|x|))
    const float ax = std::fabs(x);
    const float sp = std::max(x, 0.0f) + std::log1p(std::exp(-ax));
    return std::sqrt(std::max(sp, 0.0f));
}

RouteResult route_token(const float* gate_logits, int32_t n_experts,
                        const float* bias, const RouteConfig& cfg) {
    RouteResult r;
    if (n_experts <= 0 || cfg.n_used <= 0) return r;
    const int32_t n_used = std::min(cfg.n_used, n_experts);

    // gate_temp 为 0 或负数会让分数爆掉，按 1.0 兜底
    const float temp = (cfg.gate_temp > 0.0f) ? cfg.gate_temp : 1.0f;
    const float inv_temp = 1.0f / temp;

    // ---- 1. 打分：先除 gate_temp，再 sqrtsoftplus ----
    // 官方 model.py: scores = linear(x, w) / gate_temp
    std::vector<float> score(static_cast<size_t>(n_experts));
    for (int32_t i = 0; i < n_experts; ++i) {
        score[static_cast<size_t>(i)] =
            sqrtsoftplus(gate_logits[i] * inv_temp);
    }

    // ---- 2. 选择用的分数：加偏置（偏置只影响选择）----
    std::vector<float> sel(static_cast<size_t>(n_experts));
    for (int32_t i = 0; i < n_experts; ++i) {
        sel[static_cast<size_t>(i)] =
            score[static_cast<size_t>(i)] + (bias ? bias[i] : 0.0f);
    }

    // ---- 3. top-k by sel ----
    std::vector<int32_t> idx(static_cast<size_t>(n_experts));
    std::iota(idx.begin(), idx.end(), int32_t{0});
    std::partial_sort(
        idx.begin(), idx.begin() + n_used, idx.end(),
        [&](int32_t a, int32_t b) {
            const float va = sel[static_cast<size_t>(a)];
            const float vb = sel[static_cast<size_t>(b)];
            if (va != vb) return va > vb;
            return a < b;   // 同分按编号，保证可复现
        });

    r.experts.assign(idx.begin(), idx.begin() + n_used);

    // ---- 4. 权重用原始 score（不含偏置）----
    r.weights.resize(static_cast<size_t>(n_used));
    for (int32_t k = 0; k < n_used; ++k) {
        r.weights[static_cast<size_t>(k)] =
            score[static_cast<size_t>(r.experts[static_cast<size_t>(k)])];
    }

    if (cfg.norm_topk && n_used > 1) {
        double sum = 0.0;
        for (float w : r.weights) sum += w;
        // 官方用 1e-20 而非 norm_eps。源码注释：# not norm_eps, matches training
        const float d = static_cast<float>(sum) + 1e-20f;
        if (d > 0.0f) {
            const float inv = 1.0f / d;
            for (float& w : r.weights) w *= inv;
        }
    }

    for (float& w : r.weights) w *= cfg.route_scale;

    // dump 路由中间量（供独立验证）
    if (const char* mp = std::getenv("DSV41_DUMP_MOE")) {
        static int moe_dumped = 0;
        if (moe_dumped < 4) {
            char tag[64];
            std::snprintf(tag, sizeof(tag), "_M%02d", moe_dumped);
            ++moe_dumped;
            const std::string pre = std::string(mp) + tag;
            auto wr = [](const std::string& path, const void* data,
                         size_t bytes) {
                FILE* f = std::fopen(path.c_str(), "wb");
                if (f) { std::fwrite(data, 1, bytes, f); std::fclose(f); }
            };
            wr(pre + "_gate_logits.bin", gate_logits,
               static_cast<size_t>(n_experts) * sizeof(float));
            wr(pre + "_sel.bin", sel.data(),
               static_cast<size_t>(n_experts) * sizeof(float));
            wr(pre + "_topk_experts.bin", r.experts.data(),
               static_cast<size_t>(n_used) * sizeof(int32_t));
            wr(pre + "_topk_weights.bin", r.weights.data(),
               static_cast<size_t>(n_used) * sizeof(float));
            if (bias != nullptr) {
                wr(pre + "_bias.bin", bias,
                   static_cast<size_t>(n_experts) * sizeof(float));
            }
            std::fprintf(stderr, "[MOE-DUMP] %s n_experts=%d n_used=%d\n",
                         tag, n_experts, n_used);
        }
    }
    return r;
}

RouteResult route_token(const float* gate_logits, int32_t n_experts,
                        const float* bias, int32_t n_used, float scaling,
                        bool norm_topk, float gate_temp) {
    RouteConfig cfg;
    cfg.n_used = n_used;
    cfg.route_scale = scaling;
    cfg.norm_topk = norm_topk;
    cfg.gate_temp = gate_temp;
    return route_token(gate_logits, n_experts, bias, cfg);
}

}  // namespace dsv41
