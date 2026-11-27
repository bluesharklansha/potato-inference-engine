// diag_hc_fn.cpp -- 检查 hc_attn_fn 的加载结果
//
// 验证 load_f32_vec 修复后，24 列是否都有非零值。
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "block_forward.hpp"
#include "gguf_loader.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) {
        std::printf("usage: %s <shard1> ...\n", argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    dsv41::BlockWeights w;
    if (!dsv41::load_block_weights(loader, 0, &w, &err, nullptr)) {
        std::printf("load_block_weights 失败: %s\n", err.c_str());
        return 1;
    }

    // hc_attn_fn 应是 20480 x 24 按 [24][20480] 布局
    const int64_t stream = 20480;
    const int64_t ncol = static_cast<int64_t>(w.hc_attn_fn.size()) / stream;
    std::printf("hc_attn_fn.size() = %zu -> %lld 列 x %lld\n",
                w.hc_attn_fn.size(), (long long)ncol, (long long)stream);

    for (int64_t o = 0; o < ncol && o < 24; ++o) {
        const float* col = w.hc_attn_fn.data() + o * stream;
        int64_t nz = 0;
        double ss = 0.0;
        double mx = 0.0;
        for (int64_t i = 0; i < stream; ++i) {
            const double v = col[i];
            if (v != 0.0) ++nz;
            ss += v * v;
            if (std::fabs(v) > mx) mx = std::fabs(v);
        }
        std::printf("  col %2lld: non-zero %6lld/%lld  rms %.6f  max %.6f\n",
                    (long long)o, (long long)nz, (long long)stream,
                    std::sqrt(ss / stream), mx);
    }

    std::printf("\nhc_attn_base.size() = %zu\n", w.hc_attn_base.size());
    if (!w.hc_attn_base.empty()) {
        std::printf("  base[0..7]: ");
        for (size_t i = 0; i < 8 && i < w.hc_attn_base.size(); ++i) {
            std::printf("%.4f ", w.hc_attn_base[i]);
        }
        std::printf("\n");
    }
    std::printf("hc_attn_scale.size() = %zu\n", w.hc_attn_scale.size());
    if (!w.hc_attn_scale.empty()) {
        std::printf("  scale: ");
        for (size_t i = 0; i < w.hc_attn_scale.size(); ++i) {
            std::printf("%.4f ", w.hc_attn_scale[i]);
        }
        std::printf("\n");
    }
    return 0;
}
