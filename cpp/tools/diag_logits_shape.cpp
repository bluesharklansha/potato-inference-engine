// diag_logits_shape.cpp -- 分析 logits 的完整分布形状
//
// 现象：top-1 logit 正常（10-15），但 span5（top1-top5）只有 0.5-2.8。
//       正常语言模型 span5 应该 3-10。
//
// 这可能是：
//   a) 分布整体过平（所有 logits 挤在一起）
//   b) 分布正常但 top-1 不够突出
//   c) 高频 token 被系统性抬高
//
// 检查：
//   1. logits 的 std / min / max / 分位数
//   2. top-1 是几个 std
//   3. top-10 / top-100 / top-1000 的跨度
//   4. 各 token 的频率rank 分布（如果 top 全是高频 token 说明有问题）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) return 2;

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
    p.max_seq_len = 64;
    p.kv_dtype = dsv41::KvDtype::E4M3;
    {
        const char* g = std::getenv("DSV41_GPUS");
        if (g != nullptr && g[0] != '\0' && std::string(g) != "none") {
            std::string s2(g);
            size_t start = 0;
            while (start <= s2.size()) {
                const size_t comma = s2.find(',', start);
                const std::string tk = s2.substr(
                    start, comma == std::string::npos ? std::string::npos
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
    p.engram_cache_bytes = 1LL << 30;

    dsv41::Transformer model;
    std::printf("[载入]\n");
    if (!model.load(loader, p, &err)) {
        std::printf("载入失败: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> logits(static_cast<size_t>(p.vocab_size), 0.0f);
    std::printf("\n%-6s %-10s %-10s %-10s %-10s %-10s %s\n", "pos", "std",
                "top1", "top10sp", "top100sp", "top1_std", "top1 token");
    std::printf("%s\n", std::string(82, '-').c_str());

    int32_t next = 0;
    for (int32_t t = 0; t < 8; ++t) {
        std::string ferr;
        if (!model.forward_token(next, t, logits.data(), &ferr)) {
            std::printf("前向失败: %s\n", ferr.c_str());
            break;
        }

        // 统计
        double sum = 0.0, ss = 0.0;
        for (float v : logits) {
            sum += v;
            ss += static_cast<double>(v) * v;
        }
        const double mean = sum / logits.size();
        const double var = ss / logits.size() - mean * mean;
        const double sd = std::sqrt(var > 0 ? var : 0);

        // top-k 排序（只取前 1000）
        std::vector<float> sorted = logits;
        std::partial_sort(sorted.begin(), sorted.begin() + 1000, sorted.end(),
                          std::greater<float>());

        const double t1 = sorted[0];
        const double t10 = sorted[9];
        const double t100 = sorted[99];

        // top-1 的 token
        int32_t am = 0;
        for (int32_t i = 1; i < p.vocab_size; ++i) {
            if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(am)]) am = i;
        }

        std::printf("%-6d %-10.4f %-10.4f %-10.4f %-10.4f %-10.2f %d \"%s\"\n", t,
                    sd, t1, t1 - t10, t1 - t100, (sd > 0 ? t1 / sd : 0.0), am,
                    tok.decode(std::vector<int32_t>{am}).c_str());

        // 打印 top-20（pos=0 时）
        if (t == 0) {
            std::printf("\n=== top-20 (pos=0) ===\n");
            std::vector<std::pair<float, int32_t>> ranked;
            ranked.reserve(static_cast<size_t>(p.vocab_size));
            for (int32_t vi = 0; vi < p.vocab_size; ++vi) {
                ranked.push_back({logits[static_cast<size_t>(vi)], vi});
            }
            std::partial_sort(
                ranked.begin(), ranked.begin() + 20, ranked.end(),
                [](const std::pair<float, int32_t>& a,
                   const std::pair<float, int32_t>& b) {
                    return a.first > b.first;
                });
            for (int32_t k = 0; k < 20; ++k) {
                const int32_t id = ranked[static_cast<size_t>(k)].second;
                const std::string txt = tok.decode(std::vector<int32_t>{id});
                std::printf("  %2d: %-8d %-10.4f \"%s\"\n", k, id,
                            ranked[static_cast<size_t>(k)].first, txt.c_str());
            }
        }

        next = am;
    }
    return 0;
}
