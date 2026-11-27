// 诊断：分阶段计时，找出端到端的瓶颈
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {
double sec_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t)
        .count();
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);
    if (shards.empty()) {
        std::printf("用法: %s <part1.gguf> [...]\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);   // 关闭缓冲

    std::printf("=== 分阶段计时 ===\n");
    fflush(stdout);

    // ---- 1. 打开分片 ----
    auto t = std::chrono::steady_clock::now();
    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("[1] mmap + 解析头  %.2f 秒  张量 %d\n", sec_since(t),
                loader.stats().n_tensors);
    fflush(stdout);

    // ---- 2. tokenizer ----
    t = std::chrono::steady_clock::now();
    Tokenizer tok;
    const bool tok_ok = tok.build(loader, &err);
    std::printf("[2] tokenizer     %.2f 秒  %s\n", sec_since(t),
                tok_ok ? "OK" : err.c_str());
    fflush(stdout);
    if (!tok_ok) return 1;

    // ---- 3. 模型载入 ----
    ModelParams p;
    p.vocab_size = tok.vocab_size();
    p.max_seq_len = 128;
    p.kv_dtype = KvDtype::I8;

    Transformer model;
    t = std::chrono::steady_clock::now();
    std::printf("[3] 载入 40 层权重 ...\n");
    fflush(stdout);
    if (!model.load(loader, p, &err)) {
        std::printf("    失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("    完成  %.2f 秒\n", sec_since(t));
    fflush(stdout);

    // ---- 4. 单步前向 ----
    std::vector<float> logits(static_cast<size_t>(p.vocab_size), 0.0f);
    t = std::chrono::steady_clock::now();
    std::printf("[4] 单步前向 token=0 pos=0 ...\n");
    fflush(stdout);
    if (!model.forward_token(0, 0, logits.data(), &err)) {
        std::printf("    失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("    完成  %.2f 秒\n", sec_since(t));

    // 检查 logits
    float mx = logits[0], mn = logits[0];
    int32_t arg = 0;
    for (int32_t i = 1; i < p.vocab_size; ++i) {
        if (logits[i] > mx) { mx = logits[i]; arg = i; }
        if (logits[i] < mn) mn = logits[i];
    }
    std::printf("    logits 范围 [%.4f, %.4f]  argmax=%d\n", mn, mx, arg);
    fflush(stdout);

    // ---- 5. 第二步前向 ----
    t = std::chrono::steady_clock::now();
    std::printf("[5] 单步前向 token=argmax pos=1 ...\n");
    fflush(stdout);
    if (!model.forward_token(arg, 1, logits.data(), &err)) {
        std::printf("    失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("    完成  %.2f 秒\n", sec_since(t));
    fflush(stdout);

    std::printf("\n前向累计 %.2f 秒 / %lld 次\n", model.elapsed_seconds(),
                static_cast<long long>(model.forwards()));
    return 0;
}
