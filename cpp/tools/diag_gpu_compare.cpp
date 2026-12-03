// 对比 CPU 与 GPU 路径的端到端结果是否一致
//
// 用法：dsv41_gpu_compare <p1> <p2> <p3> <p4>
//
// 同一个模型跑两遍：先纯 CPU，再启用 GPU。
// logits 应逐位一致（因为 GEMV 已证明逐位一致）。
// 同时报告两者的耗时与显存占用。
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

double sec(std::chrono::steady_clock::time_point a,
           std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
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
    p.index_topk = 512;
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) {
        std::printf("用法: %s <p1> <p2> <p3> <p4>\n", argv[0]);
        return 2;
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3], argv[4]}, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }
    Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    const int32_t vocab = tok.vocab_size();
    std::printf("vocab %d\n\n", vocab);

    std::vector<float> logits_cpu(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> logits_gpu(static_cast<size_t>(vocab), 0.0f);

    // ---------- CPU ----------
    std::printf("=== 纯 CPU ===\n");
    {
        ModelParams p = make_params(vocab);
        Transformer m;
        auto t0 = std::chrono::steady_clock::now();
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        std::printf("  载入 %.2f 秒\n", sec(t0, t1));

        auto t2 = std::chrono::steady_clock::now();
        if (!m.forward_token(0, 0, logits_cpu.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto t3 = std::chrono::steady_clock::now();
        std::printf("  前向 %.2f 秒\n", sec(t2, t3));
        std::printf("%s", m.expert_stream().describe().c_str());
    }

    // ---------- GPU ----------
    std::printf("\n=== GPU 常驻 ===\n");
    {
        ModelParams p = make_params(vocab);
        p.gpu_devices = {0};   // 单卡（另一张 40HX 已掉）
        p.disable_engram = true;   // 实验：完全禁用 engram
        Transformer m;
        auto t0 = std::chrono::steady_clock::now();
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        std::printf("  载入（含上传）%.2f 秒\n", sec(t0, t1));
        std::printf("%s", m.gpu_store().describe().c_str());

        auto t2 = std::chrono::steady_clock::now();
        if (!m.forward_token(0, 0, logits_gpu.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto t3 = std::chrono::steady_clock::now();
        std::printf("  前向 %.2f 秒\n", sec(t2, t3));
    }

    // ---------- 比对 ----------
    std::printf("\n=== 比对 ===\n");
    int diff = 0;
    int32_t first_diff = -1;
    float max_abs = 0.0f;
    for (int32_t i = 0; i < vocab; ++i) {
        const float a = logits_cpu[static_cast<size_t>(i)];
        const float b = logits_gpu[static_cast<size_t>(i)];
        if (std::memcmp(&a, &b, 4) != 0) {
            if (first_diff < 0) first_diff = i;
            ++diff;
            max_abs = std::max(max_abs, std::fabs(a - b));
        }
    }
    std::printf("  不同的 logits: %d / %d\n", diff, vocab);
    if (diff > 0) {
        std::printf("  首个差异位置: %d, 最大绝对差 %.3e\n", first_diff,
                    max_abs);
    }

    // argmax 应一致
    int32_t am_cpu = 0, am_gpu = 0;
    for (int32_t i = 1; i < vocab; ++i) {
        if (logits_cpu[static_cast<size_t>(i)] > logits_cpu[static_cast<size_t>(am_cpu)]) am_cpu = i;
        if (logits_gpu[static_cast<size_t>(i)] > logits_gpu[static_cast<size_t>(am_gpu)]) am_gpu = i;
    }
    std::printf("  argmax: CPU=%d  GPU=%d  %s\n", am_cpu, am_gpu,
                am_cpu == am_gpu ? "一致" : "*** 不一致 ***");

    return (diff == 0 && am_cpu == am_gpu) ? 0 : 1;
}
