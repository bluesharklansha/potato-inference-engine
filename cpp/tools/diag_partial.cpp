// 部分验证：只用 part1 + part2（层 0–17），验证前 18 层能完整跑通。
//
// 用途：在 part3/part4 缺失时，证明「载入 + 前向」这条链路本身没问题。
// 层 18–39 的张量不存在，所以模型只装 18 层。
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

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);
    if (shards.empty()) {
        std::printf("用法: %s <part1> <part2>\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::printf("=== 部分验证（仅可用分片的层）===\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("分片 %d  张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    // 找出哪些层是完整的
    int32_t max_layer = -1;
    for (int32_t l = 0; l < 40; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (loader.find(p + "attn_q_a.weight") &&
            loader.find(p + "ffn_gate_exps.weight")) {
            max_layer = l;
        }
    }
    std::printf("可用层数: 0..%d (%d 层)\n", max_layer, max_layer + 1);
    if (max_layer < 0) {
        std::printf("一层都没有\n");
        return 1;
    }

    Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("vocab %d\n\n", tok.vocab_size());

    // 只装可用的层
    ModelParams p;
    p.vocab_size = tok.vocab_size();
    p.n_layers = max_layer + 1;
    p.max_seq_len = 64;
    p.kv_dtype = KvDtype::I8;

    // 让每层参数与真实配置一致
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

    Transformer model;
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[载入 %d 层]\n", p.n_layers);
    if (!model.load(loader, p, &err)) {
        std::printf("载入失败: %s\n", err.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("  完成 %.2f 秒\n\n",
                std::chrono::duration<double>(t1 - t0).count());

    std::vector<float> logits(static_cast<size_t>(p.vocab_size), 0.0f);
    auto t2 = std::chrono::steady_clock::now();
    std::printf("[前向 token=0 pos=0]\n");
    if (!model.forward_token(0, 0, logits.data(), &err)) {
        std::printf("  失败: %s\n", err.c_str());
        return 1;
    }
    auto t3 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t3 - t2).count();
    std::printf("  完成 %.2f 秒\n", sec);

    // 统计
    float mx = logits[0], mn = logits[0];
    int32_t arg = 0;
    int nonzero = 0;
    for (int32_t i = 0; i < p.vocab_size; ++i) {
        if (logits[i] > mx) { mx = logits[i]; arg = i; }
        if (logits[i] < mn) mn = logits[i];
        if (std::fabs(logits[i]) > 1e-9f) ++nonzero;
    }
    std::printf("  logits 范围 [%.4f, %.4f]  argmax=%d\n", mn, mx, arg);
    std::printf("  非零 logits: %d / %d (%.1f%%)\n", nonzero, p.vocab_size,
                100.0 * nonzero / p.vocab_size);

    bool finite = true;
    for (float v : logits) if (!std::isfinite(v)) finite = false;
    std::printf("  全部有限: %s\n", finite ? "是" : "否");

    std::printf("\n结论: %d 层前向链路可用\n", p.n_layers);
    return 0;
}
