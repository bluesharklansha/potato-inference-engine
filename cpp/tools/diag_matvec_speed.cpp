// 分阶段测速：找出单 token 的真实耗时分布
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"
#include "moe_forward.hpp"
#include "ops.hpp"

using namespace dsv41;

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t)
        .count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3], argv[4]}, &err)) return 1;
    std::printf("open ok\n");

    // 先测纯 CPU 的单次 matvec 成本
    std::printf("\n=== 单次 matvec 成本（CPU）===\n");
    struct Case { const char* name; int32_t type; };
    const Case cases[] = {
        {"blk.0.attn_q_a.weight", 0},       // Q6_K 5120->1280
        {"blk.0.ffn_gate_shexp.weight", 0}, // Q6_K 5120->2304
        {"blk.0.ffn_gate_exps.weight", 0},  // IQ1_S，整张量（不切专家）
    };
    for (const auto& c : cases) {
        QuantWeight w;
        if (!weight_by_name(loader, c.name, &w)) continue;
        // 只测单专家切片（如果是 3 维）
        std::vector<float> x(static_cast<size_t>(w.n_in),
                             static_cast<float>(((0 * 7) % 13 - 6) * 0.1f));
        std::vector<float> y(static_cast<size_t>(std::min<int64_t>(w.n_out, 2304)), 0.0f);
        std::vector<float> scratch;

        // 用切片版本，n_out 限制到 2304 避免测整个 3 维张量
        QuantWeight ws = w;
        ws.n_out = std::min<int64_t>(w.n_out, 2304);

        const int reps = 3;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            matvec_quant(ws, x.data(), y.data(), &scratch);
        }
        const double ms = ms_since(t0) / reps;
        std::printf("  %-30s %5lld->%-5lld type=%d  %.1f ms\n", c.name,
                    (long long)ws.n_in, (long long)ws.n_out, ws.type_id, ms);
    }

    // GPU 版本对比
    std::printf("\n=== 单次 matvec 成本（GPU）===\n");
    GpuWeightStore store;
    if (store.init({0, 1}, 0, &err)) {
        for (const auto& c : cases) {
            const GpuTensor* gt = store.ensure(loader, c.name, &err);
            if (!gt) {
                std::printf("  %-30s 未常驻: %s\n", c.name, err.c_str());
                continue;
            }
            std::vector<float> x(static_cast<size_t>(gt->n_in), 0.1f);
            std::vector<float> y(static_cast<size_t>(gt->n_out), 0.0f);
            const int reps = 3;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                gpu_matvec(*gt, x.data(), y.data(), &err);
            }
            const double ms = ms_since(t0) / reps;
            std::printf("  %-30s %5lld->%-5lld type=%d  %.2f ms\n", c.name,
                        (long long)gt->n_in, (long long)gt->n_out, gt->type_id,
                        ms);
        }
    }

    return 0;
}
