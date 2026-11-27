// 定位端到端 26.5 秒里未解释的 20 秒
// 做法：构造与 Transformer 相同的环境（store + expert_stream），
// 分别测 MoE 内部的各个子步骤。
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"
#include "moe.hpp"
#include "moe_forward.hpp"
#include "ops.hpp"

using namespace dsv41;

namespace {
double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2]}, &err)) return 1;

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("store init: %s\n", err.c_str());
        return 1;
    }
    ExpertStream es;
    if (!es.init(0, 16LL << 20, &err)) {
        std::printf("es init: %s\n", err.c_str());
        return 1;
    }

    MoeWeights w;
    if (!load_moe_weights(loader, 0, &w, &err, &store)) {
        std::printf("load moe: %s\n", err.c_str());
        return 1;
    }
    std::printf("store: %s", store.describe().c_str());

    MoeParams p;
    p.dim = 5120;
    p.inter_dim = 2304;
    p.n_experts = 384;
    p.n_used = 6;

    MoeWorkspace ws;
    ws.reserve(p);
    ws.expert_stream = &es;

    std::vector<float> x(5120, 0.1f);
    std::vector<float> out(5120, 0.0f);

    // 先跑一遍预热
    moe_forward_token(w, p, x.data(), &ws, out.data(), &err);

    // ---- 1. 完整 MoE 一层 ----
    const int N = 3;
    double total = 0;
    for (int i = 0; i < N; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        moe_forward_token(w, p, x.data(), &ws, out.data(), &err);
        total += ms(t0);
    }
    std::printf("\n完整 MoE 一层: %.1f ms  (x40 = %.1f 秒)\n", total / N,
                total / N * 40 / 1000);

    // ---- 2. gate_inp 单独 ----
    {
        std::vector<float> gl(384, 0.0f);
        std::vector<float> sc;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            matvec_quant(w.gate_inp, x.data(), gl.data(), &sc);
        }
        std::printf("gate_inp matvec: %.2f ms  (x40 = %.2f 秒)\n", ms(t0) / N,
                    ms(t0) / N * 40 / 1000);
    }

    // ---- 3. 单个 expert_stream->forward ----
    {
        std::vector<float> eo(5120, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N * 6; ++i) {
            es.forward(w.gate_exps, w.up_exps, w.down_exps, i % 6, x.data(),
                       eo.data(), 5120, 2304, 10.0f, 384, &err);
        }
        const double per = ms(t0) / (N * 6);
        std::printf("expert_stream 单专家: %.2f ms  (x6x40 = %.1f 秒)\n", per,
                    per * 6 * 40 / 1000);
    }

    // ---- 4. 共享专家（走 matvec，走 GPU）----
    {
        std::vector<float> so(5120, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            expert_forward(w.shared, p, x.data(), &ws, so.data(), &err);
        }
        std::printf("共享专家: %.2f ms  (x40 = %.2f 秒)\n", ms(t0) / N,
                    ms(t0) / N * 40 / 1000);
    }

    // ---- 5. y 累加 ----
    {
        std::vector<float> y(5120, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 100; ++r) {
            for (int k = 0; k < 6; ++k) {
                const float ww = 0.25f;
                for (int i = 0; i < 5120; ++i) y[i] += ww * out[i];
            }
        }
        std::printf("y 累加 6 专家: %.3f ms  (x40 = %.3f 秒)\n", ms(t0) / 100,
                    ms(t0) / 100 * 40 / 1000);
    }

    std::printf("\n%s", es.describe().c_str());
    return 0;
}
