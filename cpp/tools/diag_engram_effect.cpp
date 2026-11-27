// 对比：engram 开 vs 关，看 logits 分布差异
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {

ModelParams make_params(int32_t vocab) {
    ModelParams p;
    p.vocab_size = vocab;
    p.n_layers = 40;
    p.max_seq_len = 8;
    p.kv_dtype = KvDtype::I8;
    p.block.dim = 5120;
    p.block.attn.n_heads = 64;
    p.block.attn.head_dim = 512;
    p.block.attn.rope_head_dim = 64;
    p.block.attn.q_lora_rank = 1280;
    p.block.attn.o_lora_rank = 1024;
    p.block.attn.o_groups = 8;
    p.block.attn.window_size = 128;
    p.block.ffn.dim = 5120;
    p.block.ffn.inter_dim = 2304;
    p.block.ffn.n_experts = 384;
    p.index_topk = 512;
    p.gpu_devices = {0};
    return p;
}

void stats(const char* tag, const std::vector<float>& v) {
    float mx = v[0], mn = v[0];
    double sum = 0.0, ss = 0.0;
    int32_t arg = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(v.size()); ++i) {
        const float x = v[static_cast<size_t>(i)];
        if (x > mx) { mx = x; arg = i; }
        if (x < mn) mn = x;
        sum += x;
        ss += static_cast<double>(x) * x;
    }
    const double mean = sum / static_cast<double>(v.size());
    const double sd = std::sqrt(ss / static_cast<double>(v.size()) -
                                mean * mean);
    std::printf("%s min=%.3f max=%.3f mean=%.3f sd=%.3f argmax=%d\n", tag, mn,
                mx, mean, sd, arg);
}

}  // namespace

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
    std::printf("分片 %d 张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    const int32_t vocab = tok.vocab_size();

    std::vector<float> logits_on(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> logits_off(static_cast<size_t>(vocab), 0.0f);

    std::printf("\n=== engram 启用 ===\n");
    {
        ModelParams p = make_params(vocab);
        p.engram_cache_bytes = 1LL << 30;
        Transformer m;
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!m.forward_token(0, 0, logits_on.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        std::printf("  前向 %.2f 秒\n", s);
        stats("  logits:", logits_on);
    }

    std::printf("\n=== engram 禁用 ===\n");
    {
        ModelParams p = make_params(vocab);
        // 真正禁用 engram：把 engram 权重清空（不加载）
        p.disable_engram = true;
        Transformer m;
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        if (!m.forward_token(0, 0, logits_off.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        stats("  logits:", logits_off);
    }

    std::printf("\n=== 差异 ===\n");
    int diff = 0;
    float max_d = 0.0f;
    for (int32_t i = 0; i < vocab; ++i) {
        const float a = logits_on[static_cast<size_t>(i)];
        const float b = logits_off[static_cast<size_t>(i)];
        if (std::memcmp(&a, &b, 4) != 0) ++diff;
        const float d = std::fabs(a - b);
        if (d > max_d) max_d = d;
    }
    std::printf("  不同 %d / %d，最大绝对差 %.4f\n", diff, vocab, max_d);
    if (diff == 0) {
        std::printf("  *** engram 没有生效 ***\n");
        return 1;
    }
    std::printf("  *** engram 生效 ***\n");
    return 0;
}
