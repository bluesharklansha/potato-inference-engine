// diag_iq1s_vs_official.cpp -- 对比项目的 IQ1_S 解量化与 llama.cpp 官方实现
//
// 背景：
//   项目 cpp/include/iq_grids.hpp 的 BlockIQ1S 是
//     { uint16_t d; uint8_t qs[32]; uint16_t scales[8]; }  // 50 字节
//   而 llama.cpp 的 block_iq1_s 是
//     { ggml_half d; uint8_t qs[32]; uint8_t qh[16]; }     // 也是 50 字节
//
//   两者尺寸相同，但项目把 qh[16] 当成 scales[8]（uint16）解释。
//   本工具按官方公式重新解一遍，与项目实现逐个比较。
//
// 如果两者差异巨大，说明项目读错了格式（IQ1_S 全线受影响）。
// 如果几乎相同，说明项目用的转换脚本把数据改成了自己的布局。
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "linear.hpp"
#include "gguf_loader.hpp"
#include "iq1s_grid_table.hpp"
#include "iq_grids.hpp"

namespace {

float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = (frac != 0) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

// 官方 IQ1_S 解量化（照抄 ggml dequantize_row_iq1_s）
//   iq1s_grid: 2048 项，每项 8 个 int8
//   IQ1S_DELTA = 0.125
constexpr float kIQ1SDelta = 0.125f;

void dequant_iq1s_official(const uint8_t* block, float* y) {
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, block, 2);
    const float d = h2f(d_bits);

    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 2 + 32;   // 16 字节

    float* out = y;
    const uint8_t* q = qs;
    for (int ib = 0; ib < 8; ++ib) {
        uint16_t qh_ib = 0;
        std::memcpy(&qh_ib, qh + ib * 2, 2);
        const float dl = d * static_cast<float>(2 * ((qh_ib >> 12) & 7) + 1);
        const float delta = (qh_ib & 0x8000) ? -kIQ1SDelta : kIQ1SDelta;
        for (int l = 0; l < 4; ++l) {
            const int idx = static_cast<int>(q[l]) |
                            ((static_cast<int>((qh_ib >> (3 * l)) & 7)) << 8);
            if (idx < 0 || idx >= 2048) {
                for (int j = 0; j < 8; ++j) out[j] = 0.0f;
            } else {
                const int8_t* grid = dsv41::kIQ1SGrid2048[idx];
                for (int j = 0; j < 8; ++j) {
                    out[j] = dl * (static_cast<float>(grid[j]) + delta);
                }
            }
            out += 8;
        }
        q += 4;
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    std::string tensor = "ffn_gate_exps.weight";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf("usage: %s <shard...> [--tensor ffn_gate_exps.weight]\n",
                    argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    const std::string name = "blk.0." + tensor;
    dsv41::QuantWeight w;
    if (!dsv41::weight_by_name(loader, name, &w)) {
        std::printf("%s 取不到\n", name.c_str());
        return 1;
    }
    std::printf("%s: type=%d n_in=%lld n_out=%lld\n", name.c_str(), w.type_id,
                (long long)w.n_in, (long long)w.n_out);
    if (w.type_id != 19) {
        std::printf("不是 IQ1_S（type 19），退出\n");
        return 1;
    }

    // 取第 0 行反量化：项目实现
    std::vector<float> row_mine(static_cast<size_t>(w.n_in), 0.0f);
    if (!dsv41::dequant_row(w, 0, row_mine.data())) {
        std::printf("项目 dequant_row 失败\n");
        return 1;
    }

    // 官方实现
    const int64_t nb = w.n_in / 256;
    std::vector<float> row_off(static_cast<size_t>(w.n_in), 0.0f);
    for (int64_t b = 0; b < nb; ++b) {
        dequant_iq1s_official(w.data + b * 50,
                              row_off.data() + b * 256);
    }

    // 比较
    double maxdiff = 0.0;
    int64_t ndiff = 0;
    double ss_mine = 0.0, ss_off = 0.0;
    for (int64_t i = 0; i < w.n_in; ++i) {
        const double a = row_mine[static_cast<size_t>(i)];
        const double b = row_off[static_cast<size_t>(i)];
        ss_mine += a * a;
        ss_off += b * b;
        const double diff = std::fabs(a - b);
        if (diff > 1e-6) {
            ++ndiff;
            if (diff > maxdiff) maxdiff = diff;
        }
    }
    std::printf("\n不同元素: %lld / %lld\n", (long long)ndiff,
                (long long)w.n_in);
    std::printf("最大差异: %.8f\n", maxdiff);
    std::printf("项目 rms: %.8f   官方 rms: %.8f\n",
                std::sqrt(ss_mine / w.n_in), std::sqrt(ss_off / w.n_in));

    std::printf("\n前 16 个元素对比:\n");
    std::printf("  %-12s %-12s %s\n", "项目", "官方", "差");
    for (int i = 0; i < 16; ++i) {
        std::printf("  %-12.6f %-12.6f %.6f\n", row_mine[static_cast<size_t>(i)],
                    row_off[static_cast<size_t>(i)],
                    row_mine[static_cast<size_t>(i)] -
                        row_off[static_cast<size_t>(i)]);
    }
    return 0;
}
