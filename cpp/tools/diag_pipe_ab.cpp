// A/B 对比：流水线 vs 串行
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "expert_stream.hpp"

using namespace dsv41;

namespace {
double sec(std::chrono::steady_clock::time_point a,
           std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

bool pick(const GgufLoader& loader, const char* name, QuantWeight* w) {
    return weight_by_name(loader, name, w);
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3]}, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }

    const char* prefix = (argc >= 5) ? argv[4] : "blk.0.";
    const std::string g = std::string(prefix) + "ffn_gate_exps.weight";
    const std::string u = std::string(prefix) + "ffn_up_exps.weight";
    const std::string d = std::string(prefix) + "ffn_down_exps.weight";

    QuantWeight gw, uw, dw;
    if (!pick(loader, g.c_str(), &gw) || !pick(loader, u.c_str(), &uw) ||
        !pick(loader, d.c_str(), &dw)) {
        std::printf("找不到 %s / %s / %s\n", g.c_str(), u.c_str(), d.c_str());
        return 1;
    }
    std::printf("层 %s: gate type=%d, up type=%d, down type=%d\n", prefix,
                gw.type_id, uw.type_id, dw.type_id);

    const int32_t dim = 5120, inter = 2304, n_exp = 384;
    const int64_t rpe_g = gw.n_out / n_exp;
    const int64_t bytes = rpe_g * gw.row_bytes();
    std::printf("单专家 gate %lld 字节 (%.2f MB)\n", (long long)bytes,
                bytes / 1e6);

    std::vector<float> x(static_cast<size_t>(dim), 0.01f);
    for (int i = 0; i < dim; ++i) {
        x[static_cast<size_t>(i)] = 0.01f * static_cast<float>((i % 7) - 3);
    }
    std::vector<float> y_serial(static_cast<size_t>(dim), 0.0f);
    std::vector<float> y_pipe(static_cast<size_t>(dim), 0.0f);

    // ---- 串行路径 ----
    ExpertStream es;
    es.set_pipeline_enabled(false);
    if (!es.init(0, bytes + (1 << 20), &err)) {
        std::printf("init: %s\n", err.c_str());
        return 1;
    }
    // 预热
    es.forward(gw, uw, dw, 0, x.data(), y_serial.data(), dim, inter, 10.0f,
               n_exp, &err, -1);
    auto t0 = std::chrono::steady_clock::now();
    const int N = 5;
    for (int r = 0; r < N; ++r) {
        if (!es.forward(gw, uw, dw, static_cast<int32_t>(r), x.data(),
                        y_serial.data(), dim, inter, 10.0f, n_exp, &err, -1)) {
            std::printf("serial forward 失败: %s\n", err.c_str());
            return 1;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double serial_ms = sec(t0, t1) * 1000.0 / N;
    std::printf("\n[串行] %.2f ms/专家\n", serial_ms);

    // ---- 流水线路径 ----
    ExpertStream ep;
    ep.set_pipeline_enabled(true);
    if (!ep.init(0, bytes + (1 << 20), &err)) {
        std::printf("init: %s\n", err.c_str());
        return 1;
    }
    ep.forward(gw, uw, dw, 0, x.data(), y_pipe.data(), dim, inter, 10.0f, n_exp,
               &err, -1);
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < N; ++r) {
        if (!ep.forward(gw, uw, dw, static_cast<int32_t>(r), x.data(),
                        y_pipe.data(), dim, inter, 10.0f, n_exp, &err, -1)) {
            std::printf("pipeline forward 失败: %s\n", err.c_str());
            return 1;
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    const double pipe_ms = sec(t2, t3) * 1000.0 / N;
    std::printf("[流水线] %.2f ms/专家\n", pipe_ms);
    std::printf("加速: %.2fx\n", serial_ms / pipe_ms);

    std::printf("\n统计:\n");
    std::printf("  串行: pipelined=%lld serial=%lld\n",
                (long long)es.stats().pipelined, (long long)es.stats().serial);
    std::printf("  流水: pipelined=%lld serial=%lld\n",
                (long long)ep.stats().pipelined, (long long)ep.stats().serial);

    // ---- 数值一致性 ----
    int diff = 0;
    float maxd = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        const float a = y_serial[static_cast<size_t>(i)];
        const float b = y_pipe[static_cast<size_t>(i)];
        if (std::memcmp(&a, &b, 4) != 0) ++diff;
        const float dd = std::fabs(a - b);
        if (dd > maxd) maxd = dd;
    }
    std::printf("\n数值: 不同 %d / %d, 最大差 %.6g\n", diff, dim, maxd);

    // 外推
    std::printf("\n外推（40 层 x 6 专家 = 240 次）:\n");
    std::printf("  串行   %.2f 秒\n", serial_ms * 240 / 1000.0);
    std::printf("  流水线 %.2f 秒\n", pipe_ms * 240 / 1000.0);
    std::printf("  节省   %.2f 秒\n", (serial_ms - pipe_ms) * 240 / 1000.0);
    return 0;
}
