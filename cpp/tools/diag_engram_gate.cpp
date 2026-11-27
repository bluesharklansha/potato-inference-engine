// 检查 engram_gate 的真实数值分布
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2]}, &err)) return 1;

    for (int32_t layer : {1, 14}) {
        const std::string name =
            "blk." + std::to_string(layer) + ".engram_gate.weight";
        QuantWeight w;
        if (!weight_by_name(loader, name, &w)) {
            std::printf("layer %d: 找不到\n", layer);
            continue;
        }
        std::printf("=== %s  shape=(%lld, %lld) type=%d ===\n", name.c_str(),
                    (long long)w.n_in, (long long)w.n_out, w.type_id);

        std::vector<float> v(static_cast<size_t>(w.n_in * w.n_out), 0.0f);
        if (!dequant_row(w, 0, v.data())) {
            std::printf("  反量化失败\n");
            continue;
        }

        double sum = 0, ss = 0, amin = 1e30, amax = -1e30;
        int neg = 0, pos = 0, zero = 0;
        for (float x : v) {
            sum += x;
            ss += double(x) * x;
            if (x < amin) amin = x;
            if (x > amax) amax = x;
            if (x < 0) ++neg;
            else if (x > 0) ++pos;
            else ++zero;
        }
        const double n = static_cast<double>(v.size());
        const double mean = sum / n;
        const double sd = std::sqrt(ss / n - mean * mean);

        std::printf("  数量 %zu  min=%.6g max=%.6g mean=%.6g sd=%.6g\n",
                    v.size(), amin, amax, mean, sd);
        std::printf("  负 %d  正 %d  零 %d\n", neg, pos, zero);

        // 如果是 q*k 的乘积，全部应为正（官方初始化都是 ones）
        // 如果有负值，说明不是简单乘积
        std::printf("  前 8 个: ");
        for (int i = 0; i < 8; ++i) std::printf("%.6g ", v[static_cast<size_t>(i)]);
        std::printf("\n\n");
    }
    return 0;
}
