#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

static FILE* g_log = nullptr;

static void lg(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stdout, fmt, ap);
    va_end(ap);
    std::fflush(stdout);
    if (g_log) {
        va_start(ap, fmt);
        std::vfprintf(g_log, fmt, ap);
        va_end(ap);
        std::fflush(g_log);
    }
}

static double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static ModelParams make_params(int32_t vocab) {
    ModelParams p;
    p.vocab_size = vocab;
    p.max_seq_len = 64;
    p.kv_dtype = KvDtype::I8;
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
    return p;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // 日志写到系统临时目录（原来是硬编码的绝对路径，换机器就跑不通）
    {
        const char* td = std::getenv("TEMP");
        if (td == nullptr) td = std::getenv("TMP");
        if (td == nullptr) td = ".";
        std::string lp(td);
        lp += "/probe_log.txt";
        g_log = std::fopen(lp.c_str(), "w");
    }
    if (argc < 5) {
        lg("usage: %s <p1> <p2> <p3> <p4> [--gpu D...] [--runs N]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards{argv[1], argv[2], argv[3], argv[4]};
    std::vector<int32_t> devs;
    int runs = 1;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                devs.push_back(std::atoi(argv[++i]));
            }
        } else if (a == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        }
    }

    lg("stage1 open\n");
    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) { lg("open: %s\n", err.c_str()); return 1; }
    lg("stage2 tokenizer\n");
    Tokenizer tok;
    if (!tok.build(loader, &err)) { lg("tokenizer: %s\n", err.c_str()); return 1; }
    const int32_t vocab = tok.vocab_size();

    ModelParams p = make_params(vocab);
    p.gpu_devices = devs;

    lg("stage3 load (%d layers, %d gpu)\n", p.n_layers, (int)devs.size());
    Transformer m;
    const double t0 = now_s();
    if (!m.load(loader, p, &err)) { lg("load: %s\n", err.c_str()); return 1; }
    const double t1 = now_s();
    lg("load_seconds %.2f\n", t1 - t0);
    lg("%s", m.gpu_store().describe().c_str());
    lg("%s", m.expert_stream().describe().c_str());

    lg("stage4 forward\n");
    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
    for (int r = 0; r < runs; ++r) {
        const double a = now_s();
        if (!m.forward_token(0, 0, logits.data(), &err)) {
            lg("forward: %s\n", err.c_str());
            return 1;
        }
        const double b = now_s();
        lg("forward_run%d %.2f s\n", r + 1, b - a);
    }

    int32_t am = 0;
    float mx = logits[0];
    int nonzero = 0;
    bool finite = true;
    for (int32_t i = 0; i < vocab; ++i) {
        if (logits[i] > mx) { mx = logits[i]; am = i; }
        if (std::fabs(logits[i]) > 1e-9f) ++nonzero;
        if (!std::isfinite(logits[i])) finite = false;
    }
    lg("logits max=%.4f argmax=%d nonzero=%d/%d allfinite=%s\n", mx, am,
       nonzero, vocab, finite ? "yes" : "no");
    lg("%s", m.expert_stream().describe().c_str());

    const char* dump = std::getenv("DSV41_LOGITS_DUMP");
    if (dump) {
        FILE* f = std::fopen(dump, "wb");
        if (f) {
            std::fwrite(logits.data(), sizeof(float), (size_t)vocab, f);
            std::fclose(f);
            lg("dumped %s\n", dump);
        }
    }
    if (g_log) std::fclose(g_log);
    return 0;
}
