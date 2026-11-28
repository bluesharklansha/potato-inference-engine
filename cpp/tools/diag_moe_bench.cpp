// diag_moe_bench.cpp -- MoE 专家前向的低方差基准
//
// 问题背景：
//   端到端测速的方差已经 ±60%（同一配置 experts 在 575~1854 ms 之间跳），
//   因为模型 217 GiB > 可用内存 194 GiB，换配置就要重跑、页缓存被反复冲刷。
//   任何 5% 级别的改动都无法验证。
//
// 做法：
//   只加载**一层**的 MoE 权重，反复用**同一组 6 个专家**跑 forward_batch。
//   -> 那 6 个专家的页一直热，没有页缓存抖动。
//   -> 直接量出「每专家每层」的结构开销，和 H2D 是否被藏住。
//
// 用法：
//   diag_moe_bench <5个gguf分片> [--layer N] [--iters M] [--dev D]
//                  [--experts a,b,c,d,e,f] [--pool N] [--no-pipe] [--interp]
//     --pool N     创建 N 槽常驻池（测命中路径）
//     不带 --pool  纯流式（每次 forward_batch 都 H2D 那 6 个专家）
//     --no-pipe    关闭双缓冲流水线，走串行循环
//     --interp     按真实比例换算成「每 token」（x40 层 x n_used 专家）
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "expert_resident.hpp"
#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "moe_forward.hpp"

using namespace dsv41;  // GgufLoader / ExpertStream / MoeWeights 都在这个命名空间

static void sets_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    int32_t layer = 3;
    int32_t iters = 200;
    int32_t dev = 0;
    int32_t pool_slots = 0;
    bool no_pipe = false;
    bool interp = false;
    std::vector<int32_t> exps;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layer" && i + 1 < argc) {
            layer = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--dev" && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else if (a == "--pool" && i + 1 < argc) {
            pool_slots = std::atoi(argv[++i]);
        } else if (a == "--no-pipe") {
            // 现在的门禁是 DSV41_USE_PIPE（默认就关），旧的 DSV41_NO_PIPE 已失效。
            // 这里保持默认，不做任何事，便于脚本兼容。
            no_pipe = true;
        } else if (a == "--pipe") {
            // 打开双缓冲流水线
            sets_env("DSV41_USE_PIPE", "1");
        } else if (a == "--slots") {
            // 有常驻池时也强制走纯流式 + 槽流水线
            sets_env("DSV41_USE_SLOTS", "1");
        } else if (a == "--interp") {
            interp = true;
        } else if (a == "--experts" && i + 1 < argc) {
            const char* q = argv[++i];
            while (*q != '\0') {
                exps.push_back(std::atoi(q));
                while (*q != '\0' && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        } else if (a.rfind("--", 0) != 0) {
            shards.push_back(a);
        }
    }

    if (shards.empty()) {
        std::fprintf(stderr, "用法: %s <shard...> [--layer N] [--iters M] [--dev D] "
                             "[--experts a,b,c] [--pool N] [--no-pipe] [--interp]\n",
                     argv[0]);
        return 2;
    }
    if (exps.empty()) exps = {0, 1, 2, 3, 4, 5};

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::fprintf(stderr, "打开 GGUF 失败: %s\n", err.c_str());
        return 1;
    }

    // 本模型的 MoE 形状（与 config 一致）
    constexpr int32_t kDim = 5120;
    constexpr int32_t kInter = 2304;
    constexpr float kLimit = 10.0f;
    constexpr int32_t kNExperts = 384;

    MoeWeights w;
    if (!load_moe_weights(loader, layer, &w, &err, nullptr)) {
        std::fprintf(stderr, "加载 layer %d 的 MoE 权重失败: %s\n", layer, err.c_str());
        return 1;
    }

    ExpertStream es;
    if (!es.init(dev, 64LL << 20, &err)) {
        std::fprintf(stderr, "ExpertStream init 失败: %s\n", err.c_str());
        return 1;
    }
    es.set_layer(layer);

    ExpertResidentPool pool;
    if (pool_slots > 0) {
        ResidentConfig rc;
        rc.device = dev;
        rc.slot_bytes = 4LL << 20;
        rc.n_slots = pool_slots;
        rc.enable_prefetch = false;
        if (!pool.init(rc, &err)) {
            std::fprintf(stderr, "池 init 失败: %s\n", err.c_str());
            return 1;
        }
        es.set_resident_pool(&pool);
    }

    const int32_t n = static_cast<int32_t>(exps.size());
    std::vector<float> wts(static_cast<size_t>(n), 1.0f / static_cast<float>(n));
    std::vector<float> x(static_cast<size_t>(kDim), 0.01f);
    std::vector<float> y(static_cast<size_t>(kDim), 0.0f);

    auto run_once = [&]() -> bool {
        return es.forward_batch(w.gate_exps, w.up_exps, w.down_exps, exps.data(),
                                wts.data(), n, x.data(), y.data(), kDim, kInter,
                                kLimit, kNExperts, &err);
    };

    // 预热：让这 6 个专家的页进入页缓存 / 池
    for (int32_t i = 0; i < 8; ++i) {
        if (!run_once()) {
            std::fprintf(stderr, "预热失败: %s\n", err.c_str());
            return 1;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < iters; ++i) {
        if (!run_once()) {
            std::fprintf(stderr, "第 %d 次失败: %s\n", i, err.c_str());
            return 1;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_total =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_call = ms_total / static_cast<double>(iters);
    const double ms_per_expert = ms_call / static_cast<double>(n);

    // 每个专家的字节数（gate 2304x5120 + up 2304x5120 + down 5120x2304，IQ1_S）
    const double bytes_per_expert =
        static_cast<double>(w.gate_exps.row_bytes()) * 2304.0 +
        static_cast<double>(w.up_exps.row_bytes()) * 2304.0 +
        static_cast<double>(w.down_exps.row_bytes()) * 5120.0;

    std::printf("=== diag_moe_bench ===\n");
    std::printf("layer=%d dev=%d 专家数=%d iters=%d pool_slots=%d pipe=%s\n", layer,
                dev, n, iters, pool_slots, (std::getenv("DSV41_USE_PIPE") ? "on" : "off"));
    std::printf("每次 forward_batch : %8.3f ms\n", ms_call);
    std::printf("每专家             : %8.3f ms\n", ms_per_expert);
    if (interp) {
        const double per_layer = ms_call;
        std::printf("换算每 token(40层) : %8.1f ms\n", per_layer * 40.0);
    }
    if (pool_slots == 0) {
        const double gbs = bytes_per_expert * static_cast<double>(n) /
                           (ms_call * 1e6);
        std::printf("流式带宽           : %8.2f GB/s（每专家 %.2f MiB）\n", gbs,
                    bytes_per_expert / 1048576.0);
    }
    std::printf("\n参考：GEMV 理论 0.22 ms/专家（3 次 kernel，gate/up/down 各 ~0.072）\n");
    return 0;
}
