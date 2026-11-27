// diag_planner.cpp -- 用真实路由热度验证专家分层规划
//
// 跑若干 token 收集热度，然后按不同显存容量规划，看命中率。
//
// 用途：回答「什么时候该在显存、什么时候该在内存」。
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "expert_heat.hpp"
#include "expert_planner.hpp"
#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int32_t n_tokens = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            n_tokens = std::atoi(argv[++i]);
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf("usage: %s <shard...> [--tokens N]\n", argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    dsv41::Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer 失败: %s\n", err.c_str());
        return 1;
    }

    dsv41::ModelParams p;
    p.vocab_size = tok.vocab_size();
    p.max_seq_len = 512;
    p.kv_dtype = dsv41::KvDtype::I8;
    {
        const char* g = std::getenv("DSV41_GPUS");
        if (g != nullptr && g[0] != '\0' && std::string(g) != "none") {
            std::string s2(g);
            size_t start = 0;
            while (start <= s2.size()) {
                const size_t comma = s2.find(',', start);
                const std::string tk =
                    s2.substr(start, comma == std::string::npos
                                         ? std::string::npos
                                         : comma - start);
                if (!tk.empty()) p.gpu_devices.push_back(std::atoi(tk.c_str()));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
    }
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

    dsv41::Transformer model;
    std::printf("[载入]\n");
    if (!model.load(loader, p, &err)) {
        std::printf("载入失败: %s\n", err.c_str());
        return 1;
    }

    // 跑 n_tokens 收集热度
    std::printf("[收集热度：%d 个 token]\n", n_tokens);
    std::vector<float> logits(static_cast<size_t>(p.vocab_size), 0.0f);
    int32_t next = 0;
    for (int32_t t = 0; t < n_tokens; ++t) {
        std::string ferr;
        if (!model.forward_token(next, t, logits.data(), &ferr)) {
            std::printf("  第 %d 个 token 失败: %s\n", t, ferr.c_str());
            break;
        }
        // 贪心取下一个
        int32_t am = 0;
        float amv = logits[0];
        for (int32_t i = 1; i < p.vocab_size; ++i) {
            if (logits[static_cast<size_t>(i)] > amv) {
                amv = logits[static_cast<size_t>(i)];
                am = i;
            }
        }
        next = am;
        if ((t + 1) % 8 == 0) std::printf("  %d/%d\n", t + 1, n_tokens);
    }

    const dsv41::ExpertHeat& heat = model.expert_heat();
    std::printf("\n%s", heat.describe().c_str());

    // ---- 按不同显存容量规划 ----
    dsv41::ExpertPlanner planner;
    std::printf("\n%-14s %-8s %-10s %-10s %-8s %s\n", "显存容量", "槽位数",
                "显存专家", "RAM专家", "磁盘", "预计命中率");
    std::printf("%s\n", std::string(72, '-').c_str());

    const int64_t capacities[] = {
        1LL << 30,    // 1 GiB
        2LL << 30,    // 2 GiB
        4LL << 30,    // 4 GiB
        6LL << 30,    // 6 GiB
        8LL << 30,    // 8 GiB
        12LL << 30,   // 12 GiB
        16LL << 30,   // 16 GiB
        24LL << 30,   // 24 GiB
    };

    for (int64_t cap : capacities) {
        dsv41::PlannerConfig cfg;
        cfg.vram_bytes = cap;
        // RAM 给 200 GiB（能装下 217 GiB 模型的大部分）
        cfg.ram_bytes = 200LL << 30;
        cfg.expert_bytes = 6912000;

        const auto st = planner.plan(heat, cfg, p.n_layers, p.block.ffn.n_experts);
        std::printf("%-14lld %-8lld %-10d %-10d %-8d %.1f%%\n",
                    (long long)(cap >> 20), (long long)(cap / 6912000),
                    st.n_vram, st.n_ram, st.n_disk,
                    st.expected_hit_rate * 100.0);
    }

    // ---- 关键问题：需要多少显存才能 100% 命中 ----
    {
        const auto ranked = heat.by_heat_desc();
        std::printf("\n=== 需要多少显存才能覆盖全部观测过的专家 ===\n");
        std::printf("  观测到的 (layer,expert) 对数: %zu\n", ranked.size());
        std::printf("  每个 6.59 MiB -> 需要 %.2f GiB\n",
                    ranked.size() * 6912000.0 / 1073741824.0);

        // 覆盖 50% / 80% / 90% / 95% / 99% 热度需要多少
        double total_heat = 0.0;
        for (const auto& le : ranked) total_heat += heat.count_of(le.first, le.second);
        std::printf("\n  覆盖比例 -> 需要专家数 / 显存:\n");
        for (double frac : {0.5, 0.8, 0.9, 0.95, 0.99}) {
            double acc = 0.0;
            size_t n = 0;
            for (const auto& le : ranked) {
                acc += heat.count_of(le.first, le.second);
                ++n;
                if (acc >= total_heat * frac) break;
            }
            std::printf("    %3.0f%%: %4zu 个 = %.2f GiB\n", frac * 100.0, n,
                        n * 6912000.0 / 1073741824.0);
        }
    }
    return 0;
}
