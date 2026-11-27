// 直接测 attention 各张量的 matvec_quant 实际耗时（40 层累计）
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) return 1;

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("GPU: %s\n", err.c_str());
        return 1;
    }

    struct Item {
        const char* name;
        int32_t in;
        int32_t out;
    };
    const Item items[] = {
        {"blk.0.attn_q_a.weight", 5120, 1280},
        {"blk.0.attn_q_b.weight", 1280, 32768},
        {"blk.0.attn_kv.weight", 5120, 512},
        {"blk.0.attn_output_b.weight", 8192, 5120},
    };

    std::printf("\n=== matvec_quant 单次耗时（含 H2D/D2H）===\n");
    std::printf("%-34s %-14s %10s %10s\n", "张量", "形状", "ms/次", "是否GPU");

    const int N = 100;
    for (const auto& it : items) {
        QuantWeight w;
        if (!weight_by_name(loader, it.name, &w)) {
            std::printf("%-34s 未找到\n", it.name);
            continue;
        }
        const GpuTensor* g = store.ensure(loader, it.name, nullptr);
        if (g) w.gpu = g;

        std::vector<float> x(static_cast<size_t>(it.in), 0.01f);
        std::vector<float> y(static_cast<size_t>(it.out), 0.0f);
        std::vector<float> scratch;

        // 预热
        matvec_quant(w, x.data(), y.data(), &scratch);

        auto a = Clock::now();
        for (int i = 0; i < N; ++i) {
            matvec_quant(w, x.data(), y.data(), &scratch);
        }
        auto b = Clock::now();
        const double v = ms(a, b) / N;

        char shape[64];
        std::snprintf(shape, sizeof(shape), "%d->%d", it.in, it.out);
        std::printf("%-34s %-14s %10.3f %10s\n", it.name, shape, v,
                    g ? "是" : "否(CPU)");
    }

    // output_a 是 8 组，单独测
    std::printf("\n=== attn_output_a（8 组块对角）===\n");
    {
        QuantWeight wa;
        if (weight_by_name(loader, "blk.0.attn_output_a.weight", &wa)) {
            const int32_t groups = 8;
            const int32_t group_in = static_cast<int32_t>(wa.n_in / groups);
            const int32_t group_out = static_cast<int32_t>(wa.n_out / groups);
            std::printf("  全量 %lld->%lld, 每组 %d->%d\n", (long long)wa.n_in,
                        (long long)wa.n_out, group_in, group_out);

            std::vector<float> gin(static_cast<size_t>(group_in), 0.01f);
            std::vector<float> gout(static_cast<size_t>(group_out), 0.0f);
            std::vector<float> scratch;

            // GPU 分组
            const GpuTensor* g = store.ensure(loader, "blk.0.attn_output_a.weight",
                                              nullptr);
            if (g) {
                // 建 8 个子视图（与 attention_forward 同逻辑）
                const int64_t rpg = g->n_out / groups;
                std::vector<GpuTensor> views;
                for (int32_t k = 0; k < groups; ++k) {
                    GpuTensor v = *g;
                    v.n_out = rpg;
                    v.device_ptr = static_cast<uint8_t*>(g->device_ptr) +
                                   static_cast<int64_t>(k) * group_out *
                                       g->bytes / g->n_out;
                    views.push_back(v);
                }

                matvec_quant(wa, gin.data(), gout.data(), &scratch);

                auto t0 = Clock::now();
                for (int r = 0; r < N; ++r) {
                    for (int32_t k = 0; k < groups; ++k) {
                        gpu_matvec(views[static_cast<size_t>(k)], gin.data(),
                                   gout.data(), nullptr);
                    }
                }
                auto t1 = Clock::now();
                std::printf("  GPU 8 组: %.3f ms/层\n", ms(t0, t1) / N);
            }
        }
    }

    std::printf("\n=== 40 层外推 ===\n");
    std::printf("  wq_b 3.0 + output_a 2.4 + q_a 0.5 + kv 0.4 = 6.3 ms/层\n");
    std::printf("  x40 = 252 ms（理论）\n");
    return 0;
}
