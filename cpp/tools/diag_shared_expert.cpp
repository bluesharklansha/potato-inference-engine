// 直接测 expert_forward（共享专家路径）的真实耗时
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "moe.hpp"
#include "moe_forward.hpp"

using namespace dsv41;

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3]}, &err)) return 1;

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("GPU: %s\n", err.c_str());
        return 1;
    }

    MoeWeights w;
    if (!load_moe_weights(loader, 0, &w, &err, &store)) {
        std::printf("load_moe_weights: %s\n", err.c_str());
        return 1;
    }

    std::printf("共享专家 GPU 挂载:\n");
    std::printf("  gate: %s\n", w.shared.gate.gpu ? "是" : "否（CPU）");
    std::printf("  up  : %s\n", w.shared.up.gpu ? "是" : "否（CPU）");
    std::printf("  down: %s\n", w.shared.down.gpu ? "是" : "否（CPU）");
    std::printf("  gate_inp: %s\n\n", w.gate_inp.gpu ? "是" : "否（CPU）");

    MoeParams p;
    p.dim = 5120;
    p.inter_dim = 2304;
    p.n_experts = 384;
    p.n_used = 6;
    p.norm_topk = true;
    p.route_scale = 1.5f;
    p.gate_temp = 1.0f;
    p.swiglu_limit = 10.0f;

    MoeWorkspace ws;
    ws.reserve(p);

    std::vector<float> x(static_cast<size_t>(p.dim), 0.01f);
    std::vector<float> out(static_cast<size_t>(p.dim), 0.0f);

    // 预热
    for (int i = 0; i < 5; ++i) {
        if (!expert_forward(w.shared, p, x.data(), &ws, out.data(), &err)) {
            std::printf("expert_forward: %s\n", err.c_str());
            return 1;
        }
    }

    const int N = 100;
    auto a = Clock::now();
    for (int i = 0; i < N; ++i) {
        if (!expert_forward(w.shared, p, x.data(), &ws, out.data(), &err)) {
            std::printf("expert_forward: %s\n", err.c_str());
            return 1;
        }
    }
    auto b = Clock::now();
    const double t = ms(a, b) / N;

    std::printf("=== expert_forward（共享专家）===\n");
    std::printf("  %.3f ms/次\n", t);
    std::printf("  x40 层 = %.1f ms\n", t * 40);

    // 对照：单独测三次 matvec
    std::printf("\n=== 对照：三次 matvec 单独测 ===\n");
    std::vector<float> g_out(static_cast<size_t>(p.inter_dim), 0.0f);
    std::vector<float> u_out(static_cast<size_t>(p.inter_dim), 0.0f);
    std::vector<float> act(static_cast<size_t>(p.inter_dim), 0.0f);

    auto t0 = Clock::now();
    for (int i = 0; i < N; ++i)
        matvec_quant(w.shared.gate, x.data(), g_out.data(), &ws.row_buf);
    auto t1 = Clock::now();
    const double tg = ms(t0, t1) / N;

    t0 = Clock::now();
    for (int i = 0; i < N; ++i)
        matvec_quant(w.shared.up, x.data(), u_out.data(), &ws.row_buf);
    t1 = Clock::now();
    const double tu = ms(t0, t1) / N;

    swiglu(g_out.data(), u_out.data(), act.data(), p.inter_dim, p.swiglu_limit);

    t0 = Clock::now();
    for (int i = 0; i < N; ++i)
        matvec_quant(w.shared.down, act.data(), out.data(), &ws.row_buf);
    t1 = Clock::now();
    const double td = ms(t0, t1) / N;

    std::printf("  gate 5120->2304: %.3f ms\n", tg);
    std::printf("  up   5120->2304: %.3f ms\n", tu);
    std::printf("  down 2304->5120: %.3f ms\n", td);
    std::printf("  合计:            %.3f ms\n", tg + tu + td);
    std::printf("  expert_forward:  %.3f ms\n", t);
    std::printf("  差值:            %.3f ms  <- 每次调用的固定开销\n",
                t - (tg + tu + td));

    return 0;
}
