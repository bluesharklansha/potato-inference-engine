// diag_warmup.cpp -- 实测 RAM 预热对专家访问成本的影响
//
// 对比三组：
//   A. 冷启动（不预热）访问随机专家
//   B. 预热后再次访问同一批专家
//   C. 预热耗时
//
// 判据：
//   若 B 明显快于 A，说明预热有效。
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int32_t n_probe = 60;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--probe" && i + 1 < argc) {
            n_probe = std::atoi(argv[++i]);
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // 收集所有专家张量，供随机取样
    struct Ent {
        const dsv41::TensorRef* t;
        int32_t expert;
        int64_t bytes;
    };
    std::vector<Ent> pool;
    for (const auto& t : loader.all_tensors()) {
        if (t.name.find("ffn_gate_exps") == std::string::npos) continue;
        if (t.shape.size() != 3) continue;
        const int64_t per = t.n_bytes / t.shape[2];
        for (int32_t e = 0; e < static_cast<int32_t>(t.shape[2]); ++e) {
            pool.push_back({&t, e, per});
        }
    }
    std::printf("专家张量池: %zu 个 (layer,expert)\n", pool.size());
    if (pool.empty()) return 1;

    std::mt19937 rng(12345);
    std::uniform_int_distribution<size_t> dist(0, pool.size() - 1);

    std::vector<size_t> picks;
    for (int32_t i = 0; i < n_probe; ++i) picks.push_back(dist(rng));

    // ---- A. 冷访问 ----
    auto touch = [&](size_t idx) {
        const Ent& e = pool[idx];
        const uint8_t* p = loader.data(*e.t) + e.expert * e.bytes;
        volatile uint8_t sink = 0;
        for (int64_t k = 0; k < e.bytes; k += 4096) {
            sink = static_cast<volatile uint8_t>(p[k]);
        }
        (void)sink;
        return e.bytes;
    };

    int64_t total_bytes = 0;
    Clock::time_point t0 = Clock::now();
    for (size_t idx : picks) total_bytes += touch(idx);
    const double cold_ms = ms_since(t0);
    std::printf("\nA. 冷访问 %d 个: %.2f ms  (%.0f MiB, %.2f GB/s)\n", n_probe,
                cold_ms, total_bytes / 1048576.0,
                total_bytes / (cold_ms * 1e-3) / 1e9);

    // ---- B. 热访问（同一批）----
    t0 = Clock::now();
    for (size_t idx : picks) touch(idx);
    const double warm_ms = ms_since(t0);
    std::printf("B. 热访问同一批: %.2f ms  (%.2f GB/s)\n", warm_ms,
                total_bytes / (warm_ms * 1e-3) / 1e9);
    std::printf("   加速比: %.2fx\n", cold_ms / (warm_ms > 0 ? warm_ms : 1e-9));

    // ---- C. 全量预热耗时 ----
    std::printf("\nC. 全量预热...\n");
    int64_t last_print = 0;
    t0 = Clock::now();
    const int64_t bytes = loader.warm_up_all(
        [&](int64_t done, int64_t total, int32_t shard) {
            const int64_t pct = (total > 0) ? (done * 100 / total) : 0;
            if (pct >= last_print + 20 && pct <= 100) {
                last_print = pct;
                std::printf("   %3lld%%  分片 %d  (%.1f / %.1f GiB)\n",
                            (long long)pct, shard, done / 1073741824.0,
                            total / 1073741824.0);
            }
        });
    const double warmup_ms = ms_since(t0);
    std::printf("   预热完成: %.1f GiB, %.0f 秒, %.2f GB/s\n",
                bytes / 1073741824.0, warmup_ms / 1000.0,
                bytes / (warmup_ms * 1e-3) / 1e9);

    // ---- D. 预热后再测一批新的冷专家 ----
    std::vector<size_t> picks2;
    for (int32_t i = 0; i < n_probe; ++i) picks2.push_back(dist(rng));
    int64_t tb2 = 0;
    t0 = Clock::now();
    for (size_t idx : picks2) tb2 += touch(idx);
    const double post_ms = ms_since(t0);
    std::printf("\nD. 预热后访问另一批 %d 个: %.2f ms  (%.2f GB/s)\n", n_probe,
                post_ms, tb2 / (post_ms * 1e-3) / 1e9);
    std::printf("   相对冷访问提速: %.2fx\n",
                cold_ms / (post_ms > 0 ? post_ms : 1e-9));

    return 0;
}
