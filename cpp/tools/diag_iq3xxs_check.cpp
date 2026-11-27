// diag_iq3xxs_check.cpp -- 检查 IQ3_XXS 解量化的合理性
//
// IQ3_XXS 的官方值域：
//   db = d * (0.5 + scale) * 0.5,  scale in 0..15
//   grid 值取值 0..4（iq3xxs_grid 每字节是 0..4）
//   值 = db * grid * sign
//
// 所以每个 32 元素小组内，绝对值只能是 db * {0,1,2,3,4} 之一
// （即 5 种，其中 0 是可能的）。
//
// 检查点：
//   1. 每组的绝对值种类数应 <= 5
//   2. 整块 rms 应与其它层的 IQ2_XS/IQ2_S 同量级
#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "dequant.hpp"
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

    // 对比 blk.22（IQ2_S）、blk.23（IQ3_XXS）、blk.24（IQ2_S）
    for (int32_t layer : {22, 23, 24}) {
        const std::string name =
            "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
        dsv41::QuantWeight w;
        if (!dsv41::weight_by_name(loader, name, &w)) {
            std::printf("%s 取不到\n", name.c_str());
            continue;
        }
        std::printf("=== %s (type %d) ===\n", name.c_str(), w.type_id);

        std::vector<float> row(static_cast<size_t>(w.n_in), 0.0f);
        if (!dsv41::dequant_row(w, 0, row.data())) {
            std::printf("  反量化失败\n\n");
            continue;
        }

        double ss = 0.0;
        double mx = 0.0;
        int64_t nz = 0;
        int64_t n_nan = 0;
        for (int64_t i = 0; i < w.n_in; ++i) {
            const double v = row[static_cast<size_t>(i)];
            if (!std::isfinite(v)) {
                ++n_nan;
                continue;
            }
            if (v != 0.0) ++nz;
            ss += v * v;
            if (std::fabs(v) > mx) mx = std::fabs(v);
        }
        std::printf("  rms=%.8f  max=%.8f  non-zero=%lld/%lld  nan=%lld\n",
                    std::sqrt(ss / w.n_in), mx, (long long)nz,
                    (long long)w.n_in, (long long)n_nan);

        // 前 32 个元素（第 0 个 ib 组）
        std::printf("  前 8 个: ");
        for (int i = 0; i < 8; ++i) {
            std::printf("%.6f ", row[static_cast<size_t>(i)]);
        }
        std::printf("\n");

        // 第 0 组的绝对值种类
        std::set<float> av;
        for (int i = 0; i < 32; ++i) {
            av.insert(std::fabs(row[static_cast<size_t>(i)]));
        }
        std::printf("  第 0 组绝对值种类: %zu 个", av.size());
        if (w.type_id == 18) {
            std::printf("  %s", av.size() <= 6 ? "(合理)" : "(异常, 应<=6)");
        }
        std::printf("\n\n");
    }
    return 0;
}
