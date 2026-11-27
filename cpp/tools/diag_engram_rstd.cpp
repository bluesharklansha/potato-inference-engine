// 逐 hc 副本检查 key / x 的 RMS，找出 rstd 异常的原因
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) return 1;

    EngramHasher hasher;
    if (!hasher.build(loader, &err)) return 1;
    const TensorRef* t = loader.find("per_layer_token_embd.weight");
    if (!t) return 1;

    EngramCache cache;
    cache.attach(loader.data(*t), t->shape[1], 1LL << 30, &err);

    EngramParams p;
    p.dim = 5120;
    p.hc_mult = 4;
    p.ngram_size = hasher.ngram_size();
    p.n_heads = hasher.n_heads();
    p.head_dim = 256;

    EngramWeights w;
    if (!load_engram_weights(loader, 1, &w, &err, nullptr)) return 1;

    EngramWorkspace ws;
    ws.reserve(p);

    std::vector<int32_t> mapped(8);
    for (int i = 0; i < 8; ++i) {
        mapped[static_cast<size_t>(i)] = hasher.map_token(100 + i * 100);
    }

    hasher.hash_at(mapped.data(), 7, 1, ws.hash_ids.data());
    for (int32_t i = 0; i < p.n_hash_cols(); ++i) {
        const int64_t row = ws.hash_ids[static_cast<size_t>(i)];
        const uint8_t* src = cache.row(row);
        if (src) {
            dequant_iq4nl_row(
                src,
                ws.embed_buf.data() + static_cast<int64_t>(i) * p.head_dim,
                p.head_dim);
        }
    }
    std::memcpy(ws.flat_embed.data(), ws.embed_buf.data(),
                ws.embed_buf.size() * sizeof(float));

    std::vector<float> scratch;
    matvec_quant(w.wkv, ws.flat_embed.data(), ws.kv.data(), &scratch);

    const int32_t hc = p.hc_mult;
    const int32_t dim = p.dim;
    const float* key_all = ws.kv.data();
    const float* value = ws.kv.data() + hc * dim;

    auto rms_of = [&](const float* v, int32_t n) {
        double s = 0;
        for (int32_t i = 0; i < n; ++i) s += double(v[i]) * v[i];
        return std::sqrt(s / n);
    };

    std::printf("=== 逐 hc 副本的 key RMS ===\n");
    for (int32_t c = 0; c < hc; ++c) {
        const float* kc = key_all + static_cast<int64_t>(c) * dim;
        std::printf("  c=%d key RMS = %.6f\n", c, rms_of(kc, dim));
    }
    std::printf("  value RMS = %.6f\n", rms_of(value, dim));

    std::printf("\n=== 逐副本的 gate weight 量级 ===\n");
    for (int32_t c = 0; c < hc; ++c) {
        const float* gw = w.gate.data() + static_cast<int64_t>(c) * dim;
        double s = 0, mx = 0;
        for (int32_t i = 0; i < dim; ++i) {
            s += double(gw[i]) * gw[i];
            if (std::fabs(gw[i]) > mx) mx = std::fabs(gw[i]);
        }
        std::printf("  c=%d gate RMS = %.6f, |max| = %.6f\n", c,
                    std::sqrt(s / dim), mx);
    }

    std::printf("\n=== 模拟不同 weight 方案下的 dot ===\n");
    // 假设 x 是标准正态（模拟残差流），量级参考实测 0.1
    std::vector<float> x(static_cast<size_t>(hc) * dim, 0.0931f);

    for (int32_t c = 0; c < hc; ++c) {
        const float* xc = x.data() + static_cast<int64_t>(c) * dim;
        const float* kc = key_all + static_cast<int64_t>(c) * dim;
        const float* gw = w.gate.data() + static_cast<int64_t>(c) * dim;

        const double rms_x = rms_of(xc, dim);
        const double rms_k = rms_of(kc, dim);
        const double rstd = (1.0 / std::sqrt(rms_x * rms_x + 1e-20)) *
                            (1.0 / std::sqrt(rms_k * rms_k + 1e-20));

        double dot_w1 = 0, dot_w2 = 0;
        for (int32_t d = 0; d < dim; ++d) {
            dot_w1 += double(xc[d]) * gw[d] * kc[d];
            dot_w2 += double(xc[d]) * gw[d] * gw[d] * kc[d];
        }
        const double scale = rstd / std::sqrt(double(dim));
        std::printf("  c=%d rms_x=%.4f rms_k=%.6f rstd=%.1f "
                    "dot(w=gate)=%.4f dot(w=gate^2)=%.6f\n",
                    c, rms_x, rms_k, rstd, dot_w1 * scale, dot_w2 * scale);
    }
    return 0;
}
