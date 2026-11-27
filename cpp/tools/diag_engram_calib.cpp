// 试不同 engram_gate 解释，看哪个能让 logits 分布合理
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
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
    p.engram_cache_bytes = 1LL << 30;
    return p;
}

void stats(const char* tag, const std::vector<float>& v) {
    float mx = v[0], mn = v[0];
    double sum = 0, ss = 0;
    int32_t arg = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(v.size()); ++i) {
        const float x = v[static_cast<size_t>(i)];
        if (x > mx) { mx = x; arg = i; }
        if (x < mn) mn = x;
        sum += x;
        ss += double(x) * x;
    }
    const double mean = sum / v.size();
    const double sd = std::sqrt(ss / v.size() - mean * mean);
    std::printf("%s min=%.3f max=%.3f sd=%.3f argmax=%d\n", tag, mn, mx, sd,
                arg);
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) return 1;
    Tokenizer tok;
    if (!tok.build(loader, &err)) return 1;
    const int32_t vocab = tok.vocab_size();

    // 1. engram 关
    std::vector<float> off(static_cast<size_t>(vocab), 0.0f);
    {
        ModelParams p = make_params(vocab);
        p.disable_engram = true;
        Transformer m;
        if (!m.load(loader, p, &err)) return 1;
        if (!m.forward_token(0, 0, off.data(), &err)) return 1;
        std::printf("\n[对照] engram 关：\n");
        stats("  ", off);
    }

    // 2. engram 开（当前实现：q=k=gate）
    std::vector<float> on(static_cast<size_t>(vocab), 0.0f);
    {
        ModelParams p = make_params(vocab);
        Transformer m;
        if (!m.load(loader, p, &err)) return 1;
        if (!m.forward_token(0, 0, on.data(), &err)) return 1;
        std::printf("\n[当前实现] q=k=gate：\n");
        stats("  ", on);

        // 与对照的差异
        double num = 0, den = 0;
        for (int32_t i = 0; i < vocab; ++i) {
            const double a = on[static_cast<size_t>(i)];
            const double b = off[static_cast<size_t>(i)];
            num += (a - b) * (a - b);
            den += b * b;
        }
        std::printf("  相对偏差 ||Δ||/||off|| = %.4f\n",
                    std::sqrt(num / std::max(den, 1e-12)));
    }
    return 0;
}
