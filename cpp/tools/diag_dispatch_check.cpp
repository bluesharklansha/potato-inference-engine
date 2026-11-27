// diag_dispatch_check.cpp -- 确认 cpu_stream_matvec 的 IQ1_S 分派是否生效
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cpu_stream.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    const dsv41::TensorRef* t = nullptr;
    for (const auto& tt : loader.all_tensors()) {
        if (tt.name.find("ffn_gate_exps") != std::string::npos &&
            static_cast<int32_t>(tt.type) == 19) {
            t = &tt;
            break;
        }
    }
    if (!t) { std::printf("无 IQ1_S 专家\n"); return 1; }

    dsv41::QuantWeight w;
    if (!dsv41::make_weight(loader, *t, &w, 0)) {
        std::printf("make_weight 失败\n");
        return 1;
    }

    std::printf("=== 分派条件检查 ===\n");
    std::printf("  tensor type = %d (期望 19)\n", static_cast<int32_t>(t->type));
    std::printf("  w.type_id   = %d\n", w.type_id);
    std::printf("  w.n_in=%lld w.n_out=%lld\n", (long long)w.n_in, (long long)w.n_out);
    std::printf("  w.gpu       = %p\n", (const void*)w.gpu);
    std::printf("  w.data      = %p\n", (const void*)w.data);
    std::printf("  row_bytes   = %lld (期望 1000 = 20 块 x 50)\n", (long long)w.row_bytes());

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    std::printf("\n  n_in %% 256 = %d (必须为 0)\n", n_in % 256);
    std::printf("  n_in / 256 = %d 块\n", n_in / 256);

    // 直接调融合函数
    std::vector<float> x(static_cast<size_t>(n_in), 0.5f);
    std::vector<float> y(static_cast<size_t>(w.n_out), 0.0f);
    const bool ok = dsv41::iq1s_matvec_fused(w, x.data(), y.data(), 8);
    std::printf("\n  直接调 iq1s_matvec_fused: %s\n", ok ? "成功" : "失败");

    dsv41::CpuStreamConfig cfg;
    std::printf("\n  cfg.use_avx2 = %d  cfg.prefetch_dist = %d\n",
                (int)cfg.use_avx2, cfg.prefetch_dist);
    std::printf("  分派条件 (type==19 && use_avx2) = %d\n",
                (int)(w.type_id == 19 && cfg.use_avx2));

    // 走 cpu_stream_matvec
    std::vector<float> y2(static_cast<size_t>(w.n_out), 0.0f);
    std::vector<float> scratch;
    const bool ok2 = dsv41::cpu_stream_matvec(w, x.data(), y2.data(), &scratch, cfg);
    std::printf("  cpu_stream_matvec: %s\n", ok2 ? "成功" : "失败");

    // 比较两条路径的输出是否一致（若一致说明都走了融合）
    double maxd = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = std::fabs(y[i] - y2[i]);
        if (d > maxd) maxd = d;
    }
    std::printf("\n  两条路径最大差 = %.3e\n", maxd);
    std::printf("  结论: %s\n",
                maxd < 1e-6 ? "cpu_stream_matvec 正确使用了融合 kernel"
                            : "cpu_stream_matvec 没有走融合 kernel");
    return 0;
}
