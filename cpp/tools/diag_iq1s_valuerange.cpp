// diag_iq1s_valuerange.cpp -- 检验两种解读得到的值域是否合理
//
// IQ1_S 官方公式：y = dl * (grid[j] + delta)
//   grid[j] in {-1, 0, 1}
//   delta = +-0.125
//   dl    = d * (2*scale+1), scale in 0..7
//
// 所以每块的值只能是 4 种：dl*1.125, dl*0.875, -dl*0.875, -dl*1.125
// 即「每个块的元素只有 4 个绝对值档位」。
//
// 项目的公式：y = (kTernaryGrid[idx][...] + delta) * sign * d
//   grid in {-1,0,1}, delta in 0..15 (int8 from sc>>12)
//   所以值域是 d * (grid + 0..15) * sign
//
// 判据：如果 GGUF 是标准 IQ1_S，官方解读必须给出「每块 4 档」的规整结果。
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "iq1s_grid_table.hpp"
#include "linear.hpp"

namespace {
float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = 0.0f;
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}
}  // namespace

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
    dsv41::QuantWeight w;
    if (!dsv41::weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &w)) {
        std::printf("取不到\n");
        return 1;
    }
    if (w.type_id != 19) return 1;

    const int64_t nb = w.n_in / 256;
    std::printf("检查前 %lld 个块（共 %lld）\n\n", (long long)std::min<int64_t>(nb, 20),
                (long long)nb);

    int bad_blocks = 0;
    for (int64_t b = 0; b < std::min<int64_t>(nb, 20); ++b) {
        const uint8_t* p = w.data + b * 50;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, p, 2);
        const float d = h2f(d_bits);

        // 收集每块所有元素的值，看有几种不同绝对值
        std::set<float> abs_vals;
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qh = 0;
            std::memcpy(&qh, p + 34 + ib * 2, 2);
            const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const int idx = static_cast<int>(p[2 + ib * 4 + l]) |
                                ((static_cast<int>((qh >> (3 * l)) & 7)) << 8);
                if (idx < 0 || idx >= 2048) continue;
                for (int j = 0; j < 8; ++j) {
                    const float v =
                        dl * (static_cast<float>(dsv41::kIQ1SGrid2048[idx][j]) +
                              delta);
                    abs_vals.insert(std::fabs(v));
                }
            }
        }
        const bool ok = (abs_vals.size() <= 8);
        if (!ok) ++bad_blocks;
        std::printf("块 %2lld: d=%.6f  不同绝对值 %3zu 个  %s\n", (long long)b,
                    d, abs_vals.size(), ok ? "合理(<=8)" : "异常");
        if (b < 3) {
            std::printf("        值域: ");
            int c = 0;
            for (float v : abs_vals) {
                std::printf("%.6f ", v);
                if (++c >= 8) { std::printf("..."); break; }
            }
            std::printf("\n");
        }
    }
    std::printf("\n异常块: %d / 20\n", bad_blocks);
    return 0;
}
