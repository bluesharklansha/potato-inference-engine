// 定位 5.76 秒/token 的真实构成
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {

double ms(std::chrono::steady_clock::time_point a,
          std::chrono::steady_clock::time_point b) {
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
    // 开启全部优化开关（由环境变量控制，便于 A/B）
    p.enable_expert_cache = (std::getenv("DSV41_ECACHE") != nullptr);
    if (p.enable_expert_cache) {
        const char* ecmb = std::getenv("DSV41_ECACHE_MB");
        p.expert_cache_bytes_per_unit =
            ecmb ? (std::atoll(ecmb) << 20) : (2LL << 30);
    }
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

    // ---- 1. 载入（含 GPU 上传）----
    auto t0 = std::chrono::steady_clock::now();
    Transformer m;
    if (!m.load(loader, p, &err)) {
        std::printf("load: %s\n", err.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("=== 载入 ===\n");
    std::printf("  含 GPU 上传: %.2f 秒\n\n", ms(t0, t1) / 1000.0);

    std::printf("%s\n", m.expert_stream().describe().c_str());

    // ---- 2. 首次前向（页缓存冷）----
    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
    auto t2 = std::chrono::steady_clock::now();
    if (!m.forward_token(0, 0, logits.data(), &err)) {
        std::printf("forward: %s\n", err.c_str());
        return 1;
    }
    auto t3 = std::chrono::steady_clock::now();
    const double first = ms(t2, t3);
    std::printf("=== 首次前向（冷）===\n");
    std::printf("  %.2f 秒\n\n", first / 1000.0);

    // ---- 3. 后续前向（页缓存热）----
    std::printf("=== 后续前向（热）===\n");
    std::vector<double> times;
    for (int64_t pos = 1; pos <= 4; ++pos) {
        auto a = std::chrono::steady_clock::now();
        if (!m.forward_token(0, pos, logits.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto b = std::chrono::steady_clock::now();
        const double v = ms(a, b);
        times.push_back(v);
        std::printf("  pos %lld: %.2f 秒\n", (long long)pos, v / 1000.0);
    }

    double sum = 0;
    for (double v : times) sum += v;
    const double avg = sum / static_cast<double>(times.size());
    std::printf("\n  平均 %.2f 秒/token → %.3f tok/s\n", avg / 1000.0,
                1000.0 / avg);

    std::printf("\n=== 专家流统计 ===\n");
    const auto& st = m.expert_stream().stats();
    std::printf("  GPU 专家 %lld 次, %.2f ms\n", (long long)st.gpu_experts,
                st.gpu_ms);
    std::printf("  CPU 专家 %lld 次, %.2f ms\n", (long long)st.cpu_experts,
                st.cpu_ms);
    std::printf("  搬运 %.1f MiB\n",
                static_cast<double>(st.bytes_moved) / (1024.0 * 1024.0));
    if (st.gpu_experts > 0) {
        std::printf("  平均 %.3f ms/专家\n",
                    st.gpu_ms / static_cast<double>(st.gpu_experts));
    }
    // 常驻池命中率 —— 决定还要不要继续优化 H2D
    //
    // 注意：上面的「搬运」是无条件把张量大小累加的，**没有扣掉池命中**，
    // 所以它恒等于全量（1.7 GiB/token 级别）。真实命中率只能看这两个计数。
    if (st.resident_lookups > 0) {
        std::printf("  常驻池命中 %lld / %lld = %.2f%%\n",
                    (long long)st.resident_hits,
                    (long long)st.resident_lookups,
                    100.0 * static_cast<double>(st.resident_hits) /
                        static_cast<double>(st.resident_lookups));
    } else {
        std::printf("  常驻池命中 0 / 0（池未挂或未查询）\n");
    }

    if (m.expert_cache().ready()) {
        std::printf("\n=== 专家缓存 ===\n%s",
                    m.expert_cache().describe().c_str());
    }

    std::printf("\n=== 推算 ===\n");
    const double total_ms = avg;
    const double expert_ms = st.gpu_ms / static_cast<double>(times.size());
    std::printf("  专家部分  %.0f ms (%.1f%%)\n", expert_ms,
                expert_ms / total_ms * 100.0);
    std::printf("  其余部分  %.0f ms (%.1f%%)\n", total_ms - expert_ms,
                (total_ms - expert_ms) / total_ms * 100.0);
    return 0;
}
