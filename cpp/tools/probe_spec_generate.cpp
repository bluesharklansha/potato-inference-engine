// 临时诊断工具：按阶段单独跑 spec_generate，定位崩溃点。
// 用法：dsv41_specgen_probe <分片...> [--stage N] [--gen G]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "spec_generate.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

static double secs(std::chrono::steady_clock::time_point a,
                   std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int stage = 0;
    int n_gen = 1;
    bool use_cpu = false;
    std::string text;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--stage" && i + 1 < argc) stage = std::atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "--cpu") use_cpu = true;
        else if (a == "--text" && i + 1 < argc) text = argv[++i];
        else shards.push_back(a);
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open 失败: %s\n", err.c_str());
        return 1;
    }
    Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer 失败: %s\n", err.c_str());
        return 1;
    }

    ModelParams p;
    p.vocab_size = tok.vocab_size();
    p.max_seq_len = 64;
    p.kv_dtype = KvDtype::I8;
    if (!use_cpu) p.gpu_devices = {0};
    p.engram_cache_bytes = 1LL << 30;
    p.block.dim = 5120;
    p.block.hc_mult = 4;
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

    std::vector<int32_t> prompt;
    prompt.push_back(tok.bos_id());
    const std::string prompt_text =
        text.empty() ? std::string("The quick brown fox") : text;
    for (int32_t id : tok.encode(prompt_text)) prompt.push_back(id);
    std::printf("prompt %zu (text=\"%s\")\n", prompt.size(),
                prompt_text.c_str());

    Transformer model;
    auto t0 = std::chrono::steady_clock::now();
    if (!model.load(loader, p, &err)) {
        std::printf("load 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("load OK %.1fs\n", secs(t0, std::chrono::steady_clock::now()));

    SampleConfig greedy;
    greedy.temperature = 0.0f;

    // stage 0: 纯主模型 n_draft=0, verify off
    // stage 1: n_draft=3, verify off
    // stage 2: n_draft=3, verify on
    SpecGenConfig sc;
    sc.spec.ngram_order = 2;
    sc.spec.n_draft = (stage == 0) ? 0 : 3;
    sc.enable_verify = (stage == 2 || stage == 3);
    // stage 3：验证器用 GPU 常驻（与 stage 2 的纯 CPU 验证器对照）
    sc.verifier_use_gpu = (stage == 3);
    sc.verify_max_seq_len = static_cast<int64_t>(prompt.size()) + n_gen + 8;

    std::printf("stage %d: n_draft=%d verify=%d vgpu=%d gen=%d\n", stage,
                sc.spec.n_draft, static_cast<int>(sc.enable_verify),
                static_cast<int>(sc.verifier_use_gpu), n_gen);

    SpecGenerator g(&model, sc);
    if (!g.attach_loader(&loader, p, &err)) {
        std::printf("attach 失败: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> out;
    t0 = std::chrono::steady_clock::now();
    std::printf("calling spec_generate...\n");
    const bool ok = g.spec_generate(prompt, n_gen, greedy, 0, &out, &err);
    const double dt = secs(t0, std::chrono::steady_clock::now());
    std::printf("spec_generate ok=%d %.1fs err=%s\n", static_cast<int>(ok), dt,
                err.c_str());
    std::printf("out:");
    for (int32_t t : out) std::printf(" %d", t);
    std::printf("\n%s\n", g.describe().c_str());
    return ok ? 0 : 1;
}
