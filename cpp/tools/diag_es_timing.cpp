// 在 GPU 前向中插入计时，看各阶段耗时
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

using namespace dsv41;

static double g_memcpy_ms = 0;
static double g_gemv_ms = 0;
static int g_memcpy_cnt = 0;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3]}, &err)) return 1;

    std::printf("=== 单次专家前向的细分耗时 ===\n");

    QuantWeight gate, up, down;
    weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &gate);
    weight_by_name(loader, "blk.0.ffn_up_exps.weight", &up);
    weight_by_name(loader, "blk.0.ffn_down_exps.weight", &down);

    ExpertStream es;
    if (!es.init(0, 4LL << 20, &err)) {
        std::printf("init: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> x(5120, 0.1f), out(5120, 0.0f);

    // 预热
    es.forward(gate, up, down, 0, x.data(), out.data(), 5120, 2304, 10.0f, 384,
               &err);

    const int reps = 20;
    double total = 0;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        es.forward(gate, up, down, r % 6, x.data(), out.data(), 5120, 2304,
                   10.0f, 384, &err);
        auto t1 = std::chrono::steady_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::printf("单次专家前向总计 %.2f ms（含搬运+3次GEMV+SwiGLU）\n",
                total / reps);

    // 单独测搬运
    auto t0 = std::chrono::steady_clock::now();
    const int64_t gb = gate.total_bytes() / 384;
    std::vector<uint8_t> tmp(static_cast<size_t>(gb));
    const int memreps = 20;
    for (int r = 0; r < memreps; ++r) {
        // 模拟从 mmap 读 2.3 MB
        std::memcpy(tmp.data(),
                    gate.data + static_cast<int64_t>(r % 6) * gb,
                    static_cast<size_t>(gb));
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("纯 memcpy 单专家 2.3MB: %.2f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count() /
                    memreps);

    // CPU 参考
    auto t2 = std::chrono::steady_clock::now();
    std::vector<float> y(2304, 0.0f);
    std::vector<float> scratch;
    QuantWeight g1 = gate;
    g1.n_out = gate.n_out / 384;
    matvec_quant(g1, x.data(), y.data(), &scratch);
    auto t3 = std::chrono::steady_clock::now();
    std::printf("CPU 单次 gate GEMV: %.2f ms\n",
                std::chrono::duration<double, std::milli>(t3 - t2).count());

    return 0;
}
