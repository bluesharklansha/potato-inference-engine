// 诊断：多分片加载时张量索引是否正确
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

using namespace dsv41;

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("分片 %d  张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    for (int32_t l : {0, 16, 17, 20, 27, 32, 33, 39}) {
        const std::string n = "blk." + std::to_string(l) + ".attn_q_a.weight";
        const TensorRef* t = loader.find(n);
        if (t) {
            std::printf("  blk.%-2d attn_q_a  found  split=%d\n", l,
                        t->split_index);
        } else {
            std::printf("  blk.%-2d attn_q_a  MISSING\n", l);
        }
    }

    // 统计各 split 的张量数
    int cnt[8] = {0};
    // 无法直接枚举内部索引，用已知名字抽查
    for (int32_t l = 0; l < 40; ++l) {
        for (const char* suffix : {".attn_q_a.weight", ".ffn_gate_exps.weight"}) {
            const std::string n = "blk." + std::to_string(l) + suffix;
            const TensorRef* t = loader.find(n);
            if (t && t->split_index >= 0 && t->split_index < 8) {
                cnt[t->split_index]++;
            }
        }
    }
    std::printf("\n按 split 统计（抽查 attn_q_a + ffn_gate_exps，共 80 项）:\n");
    for (int i = 0; i < 8; ++i) {
        if (cnt[i]) std::printf("  split %d: %d\n", i, cnt[i]);
    }
    return 0;
}
