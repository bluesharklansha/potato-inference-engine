// diag_hc_cols.cpp -- 直接反量化 hc_attn_fn / hc_ffn_fn 并打印每列统计
//
// 不经过 load_block_weights（那会要求所有张量齐全），
// 只按名字取 hc_*_fn，逐行反量化后打印 24 列的 rms / max / non-zero。
//
// 用途：对比不同量化的模型（IQ1_S vs IQ2_XS），
// 判断某些列 rms 只有 1e-7 是模型本来如此，还是量化损失。
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    std::string tensor = "hc_attn_fn.weight";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf("usage: %s <shard...> [--tensor hc_attn_fn.weight]\n",
                    argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // 试 layer 0 / 20 / 39
    for (int32_t layer : {0, 20, 39}) {
        const std::string name =
            "blk." + std::to_string(layer) + "." + tensor;
        dsv41::QuantWeight w;
        if (!dsv41::weight_by_name(loader, name, &w)) {
            std::printf("%s: 取不到\n\n", name.c_str());
            continue;
        }
        std::printf("=== %s ===\n", name.c_str());
        std::printf("  n_in=%lld n_out=%lld  type=%d  bytes=%lld\n",
                    (long long)w.n_in, (long long)w.n_out, w.type_id,
                    (long long)w.total_bytes());

        std::vector<float> row(static_cast<size_t>(w.n_in), 0.0f);
        std::printf("  col:    rms         max         non-zero\n");
        for (int64_t o = 0; o < w.n_out; ++o) {
            if (!dsv41::dequant_row(w, o, row.data())) {
                std::printf("  col %2lld: 反量化失败\n", (long long)o);
                continue;
            }
            double ss = 0.0;
            double mx = 0.0;
            int64_t nz = 0;
            for (int64_t i = 0; i < w.n_in; ++i) {
                const double v = row[static_cast<size_t>(i)];
                if (v != 0.0) ++nz;
                ss += v * v;
                if (std::fabs(v) > mx) mx = std::fabs(v);
            }
            std::printf("  col %2lld: %.8f  %.8f  %lld/%lld\n", (long long)o,
                        std::sqrt(ss / static_cast<double>(w.n_in)), mx,
                        (long long)nz, (long long)w.n_in);
        }
        std::printf("\n");
    }
    return 0;
}
