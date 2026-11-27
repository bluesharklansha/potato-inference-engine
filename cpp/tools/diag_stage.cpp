// 分阶段测速：找出 26 秒的实际分布
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "block_forward.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"
#include "moe_forward.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3], argv[4]}, &err)) return 1;

    // ---- 单独测 LM head ----
    std::printf("=== LM head 5120 -> 129280 (Q6_K) ===\n");
    {
        QuantWeight head;
        if (weight_by_name(loader, "output.weight", &head)) {
            std::vector<float> x(5120, 0.1f);
            std::vector<float> y(static_cast<size_t>(head.n_out), 0.0f);
            std::vector<float> scratch;

            auto t0 = std::chrono::steady_clock::now();
            matvec_quant(head, x.data(), y.data(), &scratch);
            std::printf("  CPU: %.1f ms\n", ms_since(t0));

            GpuWeightStore store;
            std::string ge;
            if (store.init({0}, 0, &ge)) {
                const GpuTensor* gt = store.ensure(loader, "output.weight", &ge);
                if (gt) {
                    t0 = std::chrono::steady_clock::now();
                    gpu_matvec(*gt, x.data(), y.data(), &ge);
                    std::printf("  GPU: %.1f ms\n", ms_since(t0));
                } else {
                    std::printf("  GPU 常驻失败: %s\n", ge.c_str());
                }
            }
        }
    }

    // ---- 单独测注意力（一层）----
    std::printf("\n=== 注意力（一层，含全部 matvec）===\n");
    {
        AttnWeights aw;
        if (load_attn_weights(loader, 0, &aw, &err, nullptr)) {
            AttnParams p;
            p.n_heads = 64;
            p.head_dim = 512;
            p.rope_head_dim = 64;
            p.q_lora_rank = 1280;
            p.o_lora_rank = 1024;
            p.o_groups = 8;
            p.window_size = 128;
            p.compress_ratio = 0;

            LayerKvCache cache;
            std::string ce;
            cache.init(128, 512, 0, 0, KvDtype::I8, &ce);
            AttnWorkspace ws;
            std::vector<float> x(5120, 0.1f), out(5120, 0.0f);

            auto t0 = std::chrono::steady_clock::now();
            attn_forward_token(aw, p, x.data(), 0, &cache, &ws, out.data(),
                               &err, nullptr);
            std::printf("  CPU 一层: %.1f ms  (x40 = %.1f 秒)\n", ms_since(t0),
                        ms_since(t0) * 40 / 1000);

            // GPU 版
            GpuWeightStore store;
            if (store.init({0}, 0, &err)) {
                AttnWeights aw2;
                if (load_attn_weights(loader, 0, &aw2, &err, &store)) {
                    LayerKvCache c2;
                    c2.init(128, 512, 0, 0, KvDtype::I8, &ce);
                    AttnWorkspace ws2;
                    std::vector<float> o2(5120, 0.0f);
                    t0 = std::chrono::steady_clock::now();
                    attn_forward_token(aw2, p, x.data(), 0, &c2, &ws2,
                                       o2.data(), &err, nullptr);
                    std::printf("  GPU 一层: %.1f ms  (x40 = %.1f 秒)\n",
                                ms_since(t0), ms_since(t0) * 40 / 1000);
                }
            }
        }
    }

    // ---- 单独测 MoE（一层）----
    std::printf("\n=== MoE（一层，6 路由 + 1 共享）===\n");
    {
        MoeWeights mw;
        if (load_moe_weights(loader, 0, &mw, &err, nullptr)) {
            MoeParams p;
            p.dim = 5120;
            p.inter_dim = 2304;
            p.n_experts = 384;
            p.n_used = 6;
            MoeWorkspace ws;
            std::vector<float> x(5120, 0.1f), out(5120, 0.0f);

            auto t0 = std::chrono::steady_clock::now();
            moe_forward_token(mw, p, x.data(), &ws, out.data(), &err);
            const double cpu_ms = ms_since(t0);
            std::printf("  CPU 一层: %.1f ms  (x40 = %.1f 秒)\n", cpu_ms,
                        cpu_ms * 40 / 1000.0);

            GpuWeightStore store;
            if (store.init({0}, 0, &err)) {
                MoeWeights mw2;
                if (load_moe_weights(loader, 0, &mw2, &err, &store)) {
                    MoeWorkspace ws2;
                    std::vector<float> o2(5120, 0.0f);
                    t0 = std::chrono::steady_clock::now();
                    moe_forward_token(mw2, p, x.data(), &ws2, o2.data(), &err);
                    const double g_ms = ms_since(t0);
                    std::printf("  GPU(常驻)一层: %.1f ms  (x40 = %.1f 秒)\n",
                                g_ms, g_ms * 40 / 1000.0);
                }
            }
        }
    }
    return 0;
}
