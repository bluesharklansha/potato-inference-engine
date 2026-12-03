// 用真实 part5 权重验证 engram 前向注入
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

int g_fail = 0, g_pass = 0;
void check(bool c, const std::string& w) {
    if (c) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", w.c_str()); }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;

    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }
    std::printf("分片 %d, 张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    // ---- 哈希器 ----
    EngramHasher hasher;
    check(hasher.build(loader, &err), "hasher build: " + err);
    if (!hasher.ready()) {
        std::printf("hasher 未就绪\n");
        return 1;
    }
    std::printf("hasher: ngram=%d heads=%d hash_cols=%d\n", hasher.ngram_size(),
                hasher.n_heads(), hasher.n_hash_cols());
    std::printf("  layer1 参与=%d, layer14 参与=%d, layer0 参与=%d\n",
                (int)hasher.has_layer(1), (int)hasher.has_layer(14),
                (int)hasher.has_layer(0));

    // ---- 表 ----
    const TensorRef* t = loader.find("per_layer_token_embd.weight");
    check(t != nullptr, "应能找到 per_layer_token_embd.weight");
    if (!t) return 1;

    EngramCache cache;
    int64_t rows = 0;
    if (t->shape.size() >= 2) rows = t->shape[1];
    std::printf("表: %lld 行\n", (long long)rows);

    // 给一个有限预算，验证 LRU 能工作
    const int64_t budget = 256LL << 20;   // 256 MiB
    check(cache.attach(loader.data(*t), rows, budget, &err),
          "cache attach: " + err);
    check(cache.ready(), "cache 应就绪");
    std::printf("缓存预算 %lld MiB\n", (long long)(budget >> 20));

    // ---- 前向注入 ----
    EngramParams p;
    p.dim = 5120;
    p.hc_mult = 4;
    p.ngram_size = hasher.ngram_size();
    p.n_heads = hasher.n_heads();
    p.head_dim = 256;
    // 注入强度默认 0（不注入），测试要显式打开
    p.inject_scale = 1.0f;
    std::printf("参数: dim=%d hc=%d head_dim=%d hash_cols=%d\n", p.dim,
                p.hc_mult, p.head_dim, p.n_hash_cols());

    EngramWorkspace ws;
    ws.reserve(p);

    // 造一段 token 序列（用真实 token id 走 token_map）
    const int32_t seq[] = {100, 200, 300, 400, 500, 600, 700, 800};
    const int32_t n = static_cast<int32_t>(sizeof(seq) / sizeof(seq[0]));
    std::vector<int32_t> mapped(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n; ++i) mapped[static_cast<size_t>(i)] =
        hasher.map_token(seq[i]);
    std::printf("token_map: ");
    for (int32_t i = 0; i < n; ++i) std::printf("%d ", mapped[static_cast<size_t>(i)]);
    std::printf("\n");

    // 层 1 有 engram
    EngramWeights w;
    const bool has_w = load_engram_weights(loader, 1, &w, &err);
    std::printf("layer 1 engram 权重: %s", has_w ? "有" : "无");
    if (has_w) {
        std::printf(" (wkv %lld->%lld, q=%zu k=%zu)", (long long)w.wkv.n_in,
                    (long long)w.wkv.n_out, w.q_weight.size(),
                    w.k_weight.size());
    } else {
        std::printf(" (%s)", err.c_str());
    }
    std::printf("\n");

    if (!has_w) {
        // 没权重时注入应静默跳过，不报错
        std::vector<float> stream(static_cast<size_t>(p.hc_mult) * p.dim, 0.5f);
        const std::vector<float> before = stream;
        const bool injected = engram_inject_token(
            w, p, stream.data(), hasher, &cache, mapped.data(), n - 1, &ws,
            nullptr);
        check(!injected, "无权重时不应注入");
        check(stream == before, "无权重时 stream 应不变");
    } else {
        std::vector<float> stream(static_cast<size_t>(p.hc_mult) * p.dim, 0.5f);
        const std::vector<float> before = stream;

        const bool injected = engram_inject_token(
            w, p, stream.data(), hasher, &cache, mapped.data(), n - 1, &ws,
            &err);
        check(injected, "应注入成功: " + err);

        if (injected) {
            // 应该改变了 stream
            int changed = 0;
            for (size_t i = 0; i < stream.size(); ++i) {
                if (stream[i] != before[i]) ++changed;
            }
            std::printf("注入后改变了 %d / %zu 个值\n", changed, stream.size());
            check(changed > 0, "注入应改变 stream");

            // 全部有限
            bool finite = true;
            for (float v : stream) if (!std::isfinite(v)) finite = false;
            check(finite, "注入后应全为有限值");

            // 量级合理（gate 在 [0,1]，value 是嵌入量级，x 是 0.5）
            double rms = 0;
            for (float v : stream) rms += double(v) * v;
            rms = std::sqrt(rms / stream.size());
            std::printf("注入后 RMS = %.4f\n", rms);
            check(rms > 0.1 && rms < 100.0, "RMS 应在合理范围");
        }
    }

    std::printf("\n缓存: 驻留 %lld 行, 命中率 %.1f%%\n",
                (long long)(cache.resident_bytes() / kEngramRowBytes),
                cache.stats().hit_rate() * 100.0);
    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
