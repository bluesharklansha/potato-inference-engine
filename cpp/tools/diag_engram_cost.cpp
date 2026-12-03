// 量化 engram 的实际开销
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"

using namespace dsv41;

static double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}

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
    int64_t rows = t->shape[1];
    cache.attach(loader.data(*t), rows, 1LL << 30, &err);

    EngramParams p;
    p.dim = 5120;
    p.hc_mult = 4;
    p.ngram_size = hasher.ngram_size();
    p.n_heads = hasher.n_heads();
    p.head_dim = 256;

    EngramWorkspace ws;
    ws.reserve(p);

    GpuWeightStore store;
    std::string ge;
    const bool gpu_ok = store.init({0}, 0, &ge);
    std::printf("GPU: %s\n", gpu_ok ? "ok" : ge.c_str());

    EngramWeights w;
    if (!load_engram_weights(loader, 1, &w, &err, gpu_ok ? &store : nullptr)) {
        std::printf("layer 1 无 engram\n");
        return 1;
    }

    std::vector<int32_t> mapped(8);
    for (int i = 0; i < 8; ++i) mapped[static_cast<size_t>(i)] =
        hasher.map_token(100 + i * 100);

    std::vector<float> stream(static_cast<size_t>(p.hc_mult) * p.dim, 0.5f);

    // 1. 只有 hash
    {
        std::vector<int64_t> ids(static_cast<size_t>(p.n_hash_cols()));
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 100; ++r) {
            hasher.hash_at(mapped.data(), 7, 1, ids.data());
        }
        std::printf("hash_at: %.3f ms/次\n", ms(t0) / 100);
    }

    // 2. 只有查表 + 反量化
    {
        std::vector<int64_t> ids(static_cast<size_t>(p.n_hash_cols()));
        hasher.hash_at(mapped.data(), 7, 1, ids.data());
        std::vector<float> buf(static_cast<size_t>(p.n_hash_cols()) *
                               p.head_dim);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) {
            for (int32_t i = 0; i < p.n_hash_cols(); ++i) {
                const uint8_t* src = cache.row(ids[static_cast<size_t>(i)]);
                if (src) {
                    dequant_iq4nl_row(src,
                                      buf.data() + static_cast<int64_t>(i) *
                                                       p.head_dim,
                                      p.head_dim);
                }
            }
        }
        std::printf("查表+反量化 24 行: %.2f ms/次\n", ms(t0) / 10);
        std::printf("  缓存: 驻留 %lld 行, 命中率 %.1f%%\n",
                    (long long)(cache.resident_bytes() / kEngramRowBytes),
                    cache.stats().hit_rate() * 100.0);
    }

    // 3. 完整注入（第一次，冷缓存）
    {
        auto t0 = std::chrono::steady_clock::now();
        engram_inject_token(w, p, stream.data(), hasher, &cache, mapped.data(),
                            7, &ws, &err);
        std::printf("完整注入（首次，含 wkv）: %.1f ms\n", ms(t0));
    }

    // 4. 完整注入（热）
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; ++r) {
            engram_inject_token(w, p, stream.data(), hasher, &cache,
                                mapped.data(), 7, &ws, &err);
        }
        std::printf("完整注入（热，3 次平均）: %.1f ms\n", ms(t0) / 3);
    }

    std::printf("\n影响估算：层 1 和 14 各 1 次，每 token 共 2 次注入。\n");
    return 0;
}