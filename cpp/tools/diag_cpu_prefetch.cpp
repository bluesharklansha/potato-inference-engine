// diag_cpu_prefetch.cpp -- 通用反量化路径的预取有效性 + 瓶颈判定
//
// 要回答两个问题：
//   1. `prefetch_dist` 从 0 调到 64，吞吐有变化吗？
//   2. 是算力瓶颈还是内存瓶颈？（用有效带宽对比 DDR 理论值）
//
// ★ 关键：必须让工作集超过 L3（每路 45 MB），否则反复读同一块数据时
//   它一直在缓存里，预取当然无效 —— 那等于「测了个假问题」。
//   用 --cycle N 轮流读 N 个不同专家来强制走 RAM。
//
// 用法：
//   diag_cpu_prefetch <shard...> [--tensor NAME] [--expert N] [--iters N] [--cycle N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cpu_stream.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// 切出某个专家的张量视图（与 moe_forward.cpp 的 slice_expert 同一逻辑）
static bool slice_one(const QuantWeight& w, int32_t expert, int32_t n_exp,
                      QuantWeight* out) {
    if (n_exp <= 0 || expert < 0 || expert >= n_exp) return false;
    const int64_t rpe = w.n_out / n_exp;
    const int64_t rb = w.row_bytes();
    if (rpe <= 0 || rb <= 0) return false;
    *out = w;
    out->data = w.data + static_cast<int64_t>(expert) * rpe * rb;
    out->n_out = rpe;
    return true;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    std::string tensor = "blk.9.ffn_gate_exps.weight";
    int32_t expert = 0;
    int32_t iters = 30;
    int32_t cycle = 0;   // >0 时轮流读 cycle 个不同专家（工作集 > L3）

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else if (a == "--expert" && i + 1 < argc) {
            expert = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--cycle" && i + 1 < argc) {
            cycle = std::atoi(argv[++i]);
        } else if (a.rfind("--", 0) != 0) {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::fprintf(stderr,
                     "用法: %s <shard...> [--tensor NAME] [--expert N] "
                     "[--iters N] [--cycle N]\n",
                     argv[0]);
        return 2;
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::fprintf(stderr, "打开失败: %s\n", err.c_str());
        return 1;
    }
    QuantWeight w;
    if (!weight_by_name(loader, tensor, &w)) {
        std::fprintf(stderr, "找不到张量 %s\n", tensor.c_str());
        return 1;
    }
    QuantWeight sub;
    if (!slice_one(w, expert, 384, &sub)) {
        std::fprintf(stderr, "切分专家失败\n");
        return 1;
    }

    const int32_t n_in = static_cast<int32_t>(sub.n_in);
    const int32_t n_out = static_cast<int32_t>(sub.n_out);
    const int64_t row_bytes = sub.row_bytes();
    const int64_t total_bytes = row_bytes * n_out;

    std::printf("=== diag_cpu_prefetch ===\n");
    std::printf("张量 %s  专家 %d\n", tensor.c_str(), expert);
    std::printf("形状 n_in=%d n_out=%d  type=%d\n", n_in, n_out, sub.type_id);
    std::printf("单专家字节 %.2f MiB  行字节 %lld\n",
                static_cast<double>(total_bytes) / 1048576.0,
                static_cast<long long>(row_bytes));

    std::vector<float> x(static_cast<size_t>(n_in), 0.01f);
    std::vector<float> y(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> scratch(static_cast<size_t>(std::max(n_in, n_out)));

    // 准备循环用的专家视图
    std::vector<QuantWeight> views;
    if (cycle > 1) {
        views.reserve(static_cast<size_t>(cycle));
        for (int32_t e = 0; e < cycle; ++e) {
            QuantWeight v;
            if (slice_one(w, e, 384, &v)) views.push_back(v);
        }
        if (views.empty()) {
            std::fputs("--cycle 切分失败", stderr);
            std::fputc(10, stderr);
            return 1;
        }
        const double ws_mb = static_cast<double>(views.size()) *
                             static_cast<double>(total_bytes) / 1048576.0;
        std::printf("\n工作集: %zu 个专家 = %.0f MiB  (L3 每路 45 MB)\n",
                    views.size(), ws_mb);
        if (ws_mb < 45.0) {
            std::puts("  注意: 工作集小于 L3，测的仍是缓存命中场景"
                      " —— 请把 --cycle 调大");
        }
    } else {
        std::puts("\n单专家模式: 数据会常驻 L3，测的是「缓存命中」场景");
    }

    // 预热页缓存
    for (int32_t i = 0; i < 3; ++i) {
        CpuStreamConfig c{};
        cpu_stream_matvec(sub, x.data(), y.data(), &scratch, c);
    }

    std::printf("\n=== 不同预取距离（单线程，取 iters 次最小）===\n");
    std::printf("%8s %12s %10s\n", "dist", "ms", "GB/s");
    double best = 1e30;
    int32_t best_d = -1;
    const int32_t dists[] = {0, 2, 4, 8, 16, 32, 64};
    for (int32_t di = 0; di < 7; ++di) {
        const int32_t d = dists[di];
        CpuStreamConfig cfg{};
        cfg.prefetch_dist = d;

        double best_ms = 1e30;
        for (int32_t it = 0; it < iters; ++it) {
            const QuantWeight& tw =
                views.empty() ? sub : views[static_cast<size_t>(it) % views.size()];
            const auto t0 = Clock::now();
            cpu_stream_matvec(tw, x.data(), y.data(), &scratch, cfg);
            const auto t1 = Clock::now();
            const double msv = ms_between(t0, t1);
            if (msv < best_ms) best_ms = msv;
        }
        const double gbs = static_cast<double>(total_bytes) / (best_ms * 1e6);
        std::printf("%8d %12.3f %10.2f\n", d, best_ms, gbs);
        if (best_ms < best) {
            best = best_ms;
            best_d = d;
        }
    }
    std::printf("\n最好: dist=%d  %.3f ms  %.2f GB/s\n", best_d, best,
                static_cast<double>(total_bytes) / (best * 1e6));

    std::printf(
        "\n=== 瓶颈判定 ===\n"
        "  有效带宽 %.2f GB/s\n"
        "  DDR4-2133 四通道单路理论 ≈ 68 GB/s\n"
        "  远低于理论 -> 算力瓶颈；接近理论 -> 带宽瓶颈\n",
        static_cast<double>(total_bytes) / (best * 1e6));

    return 0;
}
