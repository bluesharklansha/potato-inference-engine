// 检查 5 分片时关键张量的落点是否被污染
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

using namespace dsv41;

static void dump(GgufLoader& loader, const char* name) {
    const TensorRef* t = loader.find(name);
    if (!t) {
        std::printf("  %-34s 找不到\n", name);
        return;
    }
    std::printf("  %-34s type=%-8s split=%d off=%-12lld bytes=%-12lld shape",
                name, ggml_type_name(t->type), t->split_index,
                (long long)t->offset_in_split, (long long)t->n_bytes);
    for (int64_t d : t->shape) std::printf(" %lld", (long long)d);
    std::printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;

    std::vector<std::string> n4;
    for (int i = 1; i < argc && i <= 4; ++i) n4.push_back(argv[i]);

    std::vector<std::string> n5(n4.begin(), n4.end());
    if (argc >= 6) n5.push_back(argv[5]);

    const char* names[] = {
        "token_embd.weight", "output.weight", "output_norm.weight",
        "per_layer_token_embd.weight",
        "blk.0.attn_q_a.weight", "blk.39.ffn_gate_exps.weight",
        "blk.1.engram_kv.weight",
    };

    std::printf("=== 4 分片 ===\n");
    {
        GgufLoader l;
        std::string e;
        if (!l.open(n4, &e)) {
            std::printf("open: %s\n", e.c_str());
            return 1;
        }
        std::printf("  张量 %d\n", l.stats().n_tensors);
        for (const char* n : names) dump(l, n);
    }

    if (n5.size() == 5) {
        std::printf("\n=== 5 分片 ===\n");
        GgufLoader l;
        std::string e;
        if (!l.open(n5, &e)) {
            std::printf("open: %s\n", e.c_str());
            return 1;
        }
        std::printf("  张量 %d\n", l.stats().n_tensors);
        for (const char* n : names) dump(l, n);
    }
    return 0;
}
