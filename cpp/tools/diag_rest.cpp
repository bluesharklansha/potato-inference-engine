// 拆解「其余部分」：逐子步骤计时
//
// 只看一层不够（统计抖动大），所以按 40 层累加，再除以 token 数。
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "block_forward.hpp"
#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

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
    Tokenizer tok;
    if (!tok.build(loader, &err)) return 1;
    const int32_t vocab = tok.vocab_size();

    ModelParams p = make_params(vocab);
    Transformer m;
    if (!m.load(loader, p, &err)) {
        std::printf("load: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);

    // 预热 2 次
    for (int64_t pos = 0; pos < 2; ++pos) {
        if (!m.forward_token(0, pos, logits.data(), &err)) {
            std::printf("warm: %s\n", err.c_str());
            return 1;
        }
    }

    // 测 3 次完整前向
    const int N = 3;
    double total = 0;
    double expert_gpu = 0;
    double expert_cpu = 0;

    for (int r = 0; r < N; ++r) {
        const double before_ms = m.expert_stream().stats().gpu_ms +
                                 m.expert_stream().stats().cpu_ms;
        auto a = Clock::now();
        if (!m.forward_token(7, 2 + r, logits.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto b = Clock::now();
        const double after_ms = m.expert_stream().stats().gpu_ms +
                                m.expert_stream().stats().cpu_ms;
        total += ms(a, b);
        expert_gpu += (after_ms - before_ms);
    }

    const double t = total / N;
    const double e = expert_gpu / N;

    std::printf("\n=== 单 token 实测（含 %d 层）===\n", 40);
    std::printf("  总耗时      %8.0f ms\n", t);
    std::printf("  专家部分    %8.0f ms  (%.1f%%)  <- ExpertStream 统计\n", e,
                e / t * 100.0);
    std::printf("  其余部分    %8.0f ms  (%.1f%%)\n", t - e,
                (t - e) / t * 100.0);
    std::printf("\n注意：ExpertStream 只统计 GPU kernel 时间，\n");
    std::printf("      H2D 与 Python 侧开销算在「其余部分」里。\n");
    (void)expert_cpu;
    return 0;
}
