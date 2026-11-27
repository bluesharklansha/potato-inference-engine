// 诊断：逐层尝试 load_block_weights，找出第一层失败
#include <cstdio>
#include <string>
#include <vector>

#include "block_forward.hpp"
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

    for (int32_t l = 0; l < 40; ++l) {
        BlockWeights w;
        std::string sub;
        if (!load_block_weights(loader, l, &w, &sub)) {
            std::printf("layer %2d FAILED: %s\n", l, sub.c_str());

            // 细查每个子项
            const std::string p = "blk." + std::to_string(l) + ".";
            const char* names[] = {
                "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight",
                "attn_output_a.weight", "attn_output_b.weight",
                "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
                "attn_sinks.weight",
                "ffn_gate_inp.weight", "exp_probs_b.bias",
                "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                "attn_norm.weight", "ffn_norm.weight",
                "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
                "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
            };
            for (const char* n : names) {
                const std::string full = p + n;
                const TensorRef* t = loader.find(full);
                std::printf("    %-28s %s\n", n, t ? "OK" : "MISSING");
            }
            return 1;
        }
        std::printf("layer %2d OK\n", l);
    }
    std::printf("\n全部 40 层载入成功\n");
    return 0;
}
