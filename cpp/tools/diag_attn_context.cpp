// diag_attn_context.cpp -- 检查 attention 是否真的在用上下文
//
// 现象：pos>=1 后 top-1 恒为 "."（token 16），模型像是"看不到历史"。
//
// 检查：
//   1. 每层 attention 输出与 q 的余弦相似度（如果 attention 只是在复制 q，说明它没用 kv）
//   2. attention 输出与 kv_table 里各个位置的相似度分布
//   3. 不同 pos 的 attention 输出是否相似（如果几乎相同，说明 attention 不随上下文变化）
//
// 判据：
//   - 如果 attention 输出在所有 pos 上都几乎相同 -> attention 没有利用上下文
//   - 如果 attention 输出的主要成分来自当前 token 自己 -> 也是同样问题
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "gguf_loader.hpp"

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

    // 载入层 0 的 attention 权重
    dsv41::AttnWeights w;
    if (!dsv41::load_attn_weights(loader, 0, &w, &err)) {
        std::printf("载入层 0 attention 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("=== 层 0 attention 权重 ===\n");
    std::printf("  wq_a: n_in=%lld n_out=%lld type=%d\n", (long long)w.wq_a.n_in,
                (long long)w.wq_a.n_out, w.wq_a.type_id);
    std::printf("  wq_b: n_in=%lld n_out=%lld type=%d\n", (long long)w.wq_b.n_in,
                (long long)w.wq_b.n_out, w.wq_b.type_id);
    std::printf("  wkv : n_in=%lld n_out=%lld type=%d\n", (long long)w.wkv.n_in,
                (long long)w.wkv.n_out, w.wkv.type_id);
    std::printf("  attn_sink[0..3] = %.4f %.4f %.4f %.4f\n", w.attn_sink[0],
                w.attn_sink[1], w.attn_sink[2], w.attn_sink[3]);

    // 检查 attn_sink 的分布
    {
        double ss = 0.0, mn = 1e30, mx = -1e30;
        for (float v : w.attn_sink) {
            ss += static_cast<double>(v) * v;
            mn = std::min(mn, static_cast<double>(v));
            mx = std::max(mx, static_cast<double>(v));
        }
        std::printf("  attn_sink: n=%zu rms=%.4f min=%.4f max=%.4f\n",
                    w.attn_sink.size(), std::sqrt(ss / w.attn_sink.size()), mn, mx);
    }

    // 检查 q_norm / kv_norm 的量级
    for (const auto& pr : {std::make_pair("q_norm", &w.q_norm),
                           std::make_pair("kv_norm", &w.kv_norm)}) {
        const auto* v = pr.second;
        double ss = 0.0;
        for (float x : *v) ss += static_cast<double>(x) * x;
        std::printf("  %s: n=%zu rms=%.6f\n", pr.first, v->size(),
                    std::sqrt(ss / v->size()));
    }

    // 关键：attn_sink 的绝对值如果很大，会让 attention 输出趋近 0
    //
    // sum_exp = exp(0) + exp(sink - max)
    // 如果 sink 远大于 score，sum_exp 远大于 1，输出被压得很小
    {
        const float s = w.attn_sink[0];
        std::printf("\n=== sink 的影响（以 head 0 为例）===\n");
        std::printf("  sink = %.4f\n", s);
        for (float score : {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}) {
            // 假设只有一个有效位置，score 是该位置的 logit
            const float sum_exp = std::exp(0.0f) + std::exp(s - score);
            std::printf("    score=%+.1f -> sum_exp=%.4f -> 输出缩放 = %.4f\n",
                        score, sum_exp, 1.0f / sum_exp);
        }
    }
    return 0;
}
