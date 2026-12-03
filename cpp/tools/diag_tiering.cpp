// 验证开启 tiering 后：结果不变 + 能查到分层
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
    p.block.ffn.n_experts = 384;
    p.index_topk = 512;
    return p;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 2;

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

    std::vector<float> base(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> tier(static_cast<size_t>(vocab), 0.0f);

    // ---- 基准（不开 tiering）----
    std::printf("=== 不开 tiering ===\n");
    {
        ModelParams p = make_params(vocab);
        p.gpu_devices = {0};
        Transformer m;
        auto t0 = std::chrono::steady_clock::now();
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        std::printf("  载入 %.2f 秒\n", sec(t0, t1));
        auto t2 = std::chrono::steady_clock::now();
        if (!m.forward_token(0, 0, base.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto t3 = std::chrono::steady_clock::now();
        std::printf("  前向 %.2f 秒\n", sec(t2, t3));
        std::printf("  sharded.ready = %d（应为 0）\n",
                    (int)m.sharded().ready());
    }

    // ---- 开 tiering ----
    std::printf("\n=== 开 tiering ===\n");
    {
        ModelParams p = make_params(vocab);
        p.gpu_devices = {0};
        p.enable_tiering = true;

        // 六层配置：单卡 7 GiB 显存 + 48 GiB 内存
        HotUnit gpu;
        gpu.id = 0;
        gpu.media = MediaKind::Vram;
        gpu.capacity_bytes = 7LL << 30;
        gpu.bandwidth_bytes_per_sec = 2LL << 30;
        p.storage.units.push_back(gpu);
        p.storage.ram_budget_bytes = 48LL << 30;

        Transformer m;
        auto t0 = std::chrono::steady_clock::now();
        if (!m.load(loader, p, &err)) {
            std::printf("load: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        std::printf("  载入 %.2f 秒\n", sec(t0, t1));
        std::printf("  sharded.ready = %d\n", (int)m.sharded().ready());
        std::printf("%s", m.sharded().describe().c_str());

        auto t2 = std::chrono::steady_clock::now();
        if (!m.forward_token(0, 0, tier.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto t3 = std::chrono::steady_clock::now();
        std::printf("  前向 %.2f 秒\n", sec(t2, t3));

        std::printf("%s", m.expert_stream().describe().c_str());
        std::printf("  调度统计: 命中L1=%lld 需搬运=%lld 命中率=%.1f%%\n",
                    (long long)m.sharded().stats().hits_l1,
                    (long long)m.sharded().stats().misses,
                    m.sharded().stats().l1_hit_rate() * 100.0);
        {
            const auto& pa = m.sharded().stats().per_unit_assignments;
            std::printf("  各 unit 分到专家:");
            for (int64_t v : pa) std::printf(" %lld", (long long)v);
            std::printf("\n");
        }

        // 抽查分层查询
        std::printf("  分层抽查 (layer, expert) -> tier/unit:\n");
        for (int32_t l : {0, 20, 39}) {
            for (int32_t e : {0, 200}) {
                std::printf("    (%2d,%3d) -> L%d unit=%d\n", l, e,
                            static_cast<int>(m.sharded().tier_of(l, e)),
                            m.sharded().unit_of(l, e));
            }
        }
    }

    // ---- 比对 ----
    std::printf("\n=== 比对 ===\n");
    int diff = 0;
    for (int32_t i = 0; i < vocab; ++i) {
        if (std::memcmp(&base[static_cast<size_t>(i)],
                        &tier[static_cast<size_t>(i)], 4) != 0) {
            ++diff;
        }
    }
    std::printf("  不同的 logits: %d / %d\n", diff, vocab);
    if (diff == 0) {
        std::printf("  *** 开启 tiering 不改变数值结果 ***\n");
    }
    return diff == 0 ? 0 : 1;
}
