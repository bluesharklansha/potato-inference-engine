// 检查 engram wkv 的输出量级（GPU vs CPU）
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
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
    if (!t) {
        std::printf("无 engram 表\n");
        return 1;
    }

    EngramCache cache;
    cache.attach(loader.data(*t), t->shape[1], 1LL << 30, &err);

    EngramParams p;
    p.dim = 5120;
    p.hc_mult = 4;
    p.ngram_size = hasher.ngram_size();
    p.n_heads = hasher.n_heads();
    p.head_dim = 256;

    std::vector<int32_t> mapped(8);
    for (int i = 0; i < 8; ++i) {
        mapped[static_cast<size_t>(i)] = hasher.map_token(100 + i * 100);
    }

    for (int use_gpu = 0; use_gpu <= 1; ++use_gpu) {
        GpuWeightStore store;
        std::string ge;
        bool gpu_ok = false;
        if (use_gpu) gpu_ok = store.init({0}, 0, &ge);

        EngramWeights w;
        if (!load_engram_weights(loader, 1, &w, &err,
                                 gpu_ok ? &store : nullptr)) {
            std::printf("layer 1 无权重\n");
            return 1;
        }

        std::printf("=== %s (wkv.gpu=%s) ===\n", use_gpu ? "GPU" : "CPU",
                    w.wkv.gpu ? "有" : "无");

        EngramWorkspace w2;
        w2.reserve(p);
        hasher.hash_at(mapped.data(), 7, 1, w2.hash_ids.data());

        for (int32_t i = 0; i < p.n_hash_cols(); ++i) {
            const int64_t row = w2.hash_ids[static_cast<size_t>(i)];
            const uint8_t* src = cache.row(row);
            if (src) {
                dequant_iq4nl_row(
                    src,
                    w2.embed_buf.data() + static_cast<int64_t>(i) * p.head_dim,
                    p.head_dim);
            }
        }
        std::memcpy(w2.flat_embed.data(), w2.embed_buf.data(),
                    w2.embed_buf.size() * sizeof(float));

        double in_rms = 0;
        for (float v : w2.flat_embed) in_rms += static_cast<double>(v) * v;
        in_rms = std::sqrt(in_rms / w2.flat_embed.size());
        std::printf("  输入(embed) RMS = %.5f\n", in_rms);

        std::vector<float> scratch;
        if (!matvec_quant(w.wkv, w2.flat_embed.data(), w2.kv.data(),
                          &scratch)) {
            std::printf("  wkv 失败\n");
            continue;
        }

        const int32_t nkey = p.hc_mult * p.dim;
        auto rms_of = [&](int32_t from, int32_t n) {
            double s = 0;
            for (int32_t i = 0; i < n; ++i) {
                const double v = w2.kv[static_cast<size_t>(from + i)];
                s += v * v;
            }
            return std::sqrt(s / n);
        };
        std::printf("  key   RMS = %.5f (%d 个)\n", rms_of(0, nkey), nkey);
        std::printf("  value RMS = %.5f (%d 个)\n", rms_of(nkey, p.dim),
                    p.dim);

        int nonfinite = 0, nonzero = 0;
        for (float v : w2.kv) {
            if (!std::isfinite(v)) ++nonfinite;
            if (std::fabs(v) > 1e-12f) ++nonzero;
        }
        std::printf("  kv: 非有限 %d, 非零 %d / %zu\n", nonfinite, nonzero,
                    w2.kv.size());
    }
    return 0;
}
