// diag_cpu_prefetch.cpp -- 通用反量化路径的预取有效性 + 瓶颈判定
//
// 要回答两个问题：
//   1. `prefetch_dist` 从 0 调到 32，吞吐有变化吗？
//      -> 没变化 = 预取不是瓶颈（数据已经被硬件预取器拿进来了）
//   2. 是算力瓶颈还是内存瓶颈？
//      -> 用有效带宽对比 DDR 峰值。若有效带宽 << 峰值，就是算力瓶颈。
//
// 用真实 GGUF 的专家权重（IQ2_XS 等），不构造假数据。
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

using namespace dsv41;  // QuantWeight / weight_by_name / cpu_stream_matvec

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

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else if (a == "--expert" && i + 1 < argc) {
            expert = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a.rfind("--", 0) != 0) {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::fprintf(stderr,
                     "用法: %s <shard...> [--tensor NAME] [--expert N] [--iters N]\n",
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
    std::printf("总字节 %.2f MiB  行字节 %lld\n",
                static_cast<double>(total_bytes) / 1048576.0,
                static_cast<long long>(row_bytes));

    std::vector<float> x(static_cast<size_t>(n_in), 0.01f);
    std::vector<float> y(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> scratch(static_cast<size_t>(std::max(n_in, n_out)));

    // 预热：把这批数据拉进页缓存
    for (int32_t i = 0; i < 3; ++i) {
        CpuStreamConfig c{};
        cpu_stream_matvec(sub, x.data(), y.data(), &scratch, c);
    }

    std::printf("\n=== 不同预取距离（单线程）===\n");
    std::printf("%8s %10s %12s\n", "dist", "ms", "GB/s");
    double best = 1e30;
    int32_t best_d = -1;
    for (int32_t d : {0, 2, 4, 8, 16, 32, 64}) {
        CpuStreamConfig cfg{};
        cfg.prefetch_dist = d;

        double best_ms = 1e30;
        for (int32_t it = 0; it < iters; ++it) {
            const auto t0 = Clock::now();
            cpu_stream_matvec(sub, x.data(), y.data(), &scratch, cfg);
            const auto t1 = Clock::now();
            best_ms = std::min(best_ms, ms_between(t0, t1));
        }
        const double gbs = static_cast<double>(total_bytes) / (best_ms * 1e6);
        // 元素吞吐：本文件里 total_bytes/1.7bit ≈ 元素数，直接用字节数换成
        // 「每毫秒处理多少 KiB」更直观，避免假精度
        std::printf("%8d %10.3f %12.2f\n", d, best_ms, gbs);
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
        "  DDR4-2133 四通道单路理论 ≈ 68 GB/s（本机双路）\n"
        "  若有效带宽远低于理论 -> **算力瓶颈**，预取/内存不是瓶颈\n",
        static_cast<double>(total_bytes) / (best * 1e6));

    return 0;
}
