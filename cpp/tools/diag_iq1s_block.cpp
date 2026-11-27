// diag_iq1s_block.cpp -- 打印一个 IQ1_S 块的原始字节和两种解读
//
// 目的：判断项目的 BlockIQ1S 字段布局是否正确。
// 官方：{ fp16 d; uint8_t qs[32]; uint8_t qh[16]; }
// 项目：{ uint16_t d; uint8_t qs[32]; uint16_t scales[8]; }
// 尺寸都是 50 字节。
#include <cmath>
#include <cstdio>
#include <cstring>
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
    if (shards.empty()) {
        std::printf("usage: %s <shard...>\n", argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    dsv41::QuantWeight w;
    if (!dsv41::weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &w)) {
        std::printf("取不到权重\n");
        return 1;
    }
    if (w.type_id != 19) {
        std::printf("不是 IQ1_S\n");
        return 1;
    }

    // 打印前 3 个块的原始字节
    for (int32_t blk = 0; blk < 3; ++blk) {
        const uint8_t* p = w.data + static_cast<int64_t>(blk) * 50;
        std::printf("=== 块 %d 原始 50 字节 ===\n", blk);
        for (int r = 0; r < 5; ++r) {
            std::printf("  +%2d: ", r * 10);
            for (int c = 0; c < 10; ++c) {
                std::printf("%02x ", p[r * 10 + c]);
            }
            std::printf("\n");
        }

        uint16_t d_bits = 0;
        std::memcpy(&d_bits, p, 2);
        std::printf("  [官方] d = fp16(0x%04x) = %.8f\n", d_bits, h2f(d_bits));

        // 官方 qh[16]（在 +34 起）
        std::printf("  [官方] qh[0..7] = ");
        for (int i = 0; i < 8; ++i) std::printf("%02x ", p[34 + i]);
        std::printf("\n");
        for (int ib = 0; ib < 2; ++ib) {
            uint16_t qh_ib = 0;
            std::memcpy(&qh_ib, p + 34 + ib * 2, 2);
            const int scale_bits = (qh_ib >> 12) & 7;
            const float dl = h2f(d_bits) * static_cast<float>(2 * scale_bits + 1);
            const float delta = (qh_ib & 0x8000) ? -0.125f : 0.125f;
            std::printf("  [官方] ib=%d qh=0x%04x scale=%d dl=%.8f delta=%+.3f\n",
                        ib, qh_ib, scale_bits, dl, delta);
        }

        // 项目的 scales[8]（在 +34 起，按 uint16 读）
        std::printf("  [项目] scales[0..3] = ");
        for (int i = 0; i < 4; ++i) {
            uint16_t sc = 0;
            std::memcpy(&sc, p + 34 + i * 2, 2);
            std::printf("0x%04x ", sc);
        }
        std::printf("\n");
        for (int g = 0; g < 4; ++g) {
            uint16_t sc = 0;
            std::memcpy(&sc, p + 34 + g * 2, 2);
            const int grid_idx = sc & 0x0F;
            const int delta = static_cast<int8_t>(sc >> 12);
            std::printf("  [项目] g=%d sc=0x%04x grid_idx=%d delta=%d\n", g, sc,
                        grid_idx, delta);
        }
        std::printf("\n");
    }
    return 0;
}
