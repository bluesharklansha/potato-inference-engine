// 最小复现：加载一层并检查 valid()
#include <cstdio>
#include <string>
#include <vector>

#include "block_forward.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"

using namespace dsv41;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3], argv[4]}, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }

    // 1. 不用 GPU
    std::printf("=== 纯 CPU 加载层 0 ===\n");
    {
        BlockWeights w;
        std::string e;
        if (!load_block_weights(loader, 0, &w, &e, nullptr)) {
            std::printf("  fail: %s\n", e.c_str());
            return 1;
        }
        std::printf("  valid=%d attn=%d ffn=%d\n", (int)w.valid(),
                    (int)w.attn.valid(), (int)w.ffn.valid());
        std::printf("  wq_a=%d wq_b=%d wkv=%d wo_a=%d wo_b=%d\n",
                    (int)w.attn.wq_a.valid(), (int)w.attn.wq_b.valid(),
                    (int)w.attn.wkv.valid(), (int)w.attn.wo_a.valid(),
                    (int)w.attn.wo_b.valid());
        std::printf("  MOE: gate_inp=%d bias=%d gate_exps=%d up_exps=%d "
                    "down_exps=%d shared=%d\n",
                    (int)w.ffn.gate_inp.valid(), (int)!w.ffn.bias.empty(),
                    (int)w.ffn.gate_exps.valid(), (int)w.ffn.up_exps.valid(),
                    (int)w.ffn.down_exps.valid(), (int)w.ffn.shared.valid());
    }

    // 2. 用 GPU
    std::printf("\n=== GPU 加载层 0 ===\n");
    GpuWeightStore store;
    std::string ge;
    if (!store.init({0}, 0, &ge)) {
        std::printf("  store init 失败: %s\n", ge.c_str());
        return 1;
    }
    {
        BlockWeights w;
        std::string e;
        if (!load_block_weights(loader, 0, &w, &e, &store)) {
            std::printf("  fail: %s\n", e.c_str());
            return 1;
        }
        std::printf("  valid=%d attn=%d ffn=%d\n", (int)w.valid(),
                    (int)w.attn.valid(), (int)w.ffn.valid());
        std::printf("  wq_a=%d wq_b=%d wkv=%d wo_a=%d wo_b=%d\n",
                    (int)w.attn.wq_a.valid(), (int)w.attn.wq_b.valid(),
                    (int)w.attn.wkv.valid(), (int)w.attn.wo_a.valid(),
                    (int)w.attn.wo_b.valid());
        std::printf("  q_norm=%zu kv_norm=%zu sink=%zu\n",
                    w.attn.q_norm.size(), w.attn.kv_norm.size(),
                    w.attn.attn_sink.size());
        std::printf("  MOE: gate_inp=%d bias=%d gate_exps=%d up_exps=%d "
                    "down_exps=%d shared=%d\n",
                    (int)w.ffn.gate_inp.valid(), (int)!w.ffn.bias.empty(),
                    (int)w.ffn.gate_exps.valid(), (int)w.ffn.up_exps.valid(),
                    (int)w.ffn.down_exps.valid(), (int)w.ffn.shared.valid());
        int n = 0;
        for (int i = 0; i < 8; ++i) if (w.attn.wo_a_groups[i]) ++n;
        std::printf("  wo_a_groups 非空: %d\n", n);
    }
    std::printf("\nALL OK\n");
    return 0;
}
