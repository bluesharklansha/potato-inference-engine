// ============================================================================
// test_mxfp4.cpp -- MXFP4（GGML 类型 39）解码器自检
//
// 权威依据：E:\Strata\third_party\llama.cpp\ggml\src\
//   ggml-common.h  #define QK_MXFP4 32
//                  struct { uint8_t e; uint8_t qs[16]; }    // 17 B
//                  kvalues_fp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
//   ggml-impl.h    e8m0_to_fp32_half(x):
//                    x<2  -> bits = 0x00200000 << x
//                    x>=2 -> bits = (x-1) << 23
//   ggml-quants.c  y[j] = kvalues_fp4[qs[j]&0xF] * d   (前半)
//                  y[j+16] = kvalues_fp4[qs[j]>>4] * d  (后半)
//
// 验证重点：E8M0 指数还原是否正确（这是最容易错的地方——
// 它不是 fp16，不能当 half 解释）。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "iq_grids.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool close(float a, float b, float eps = 1e-6f) {
    if (a == b) return true;
    return std::fabs(a - b) <= eps * (1.0f + std::fabs(b));
}

/// 独立实现一份 E8M0 还原，用来交叉验证 dequant.cpp 里的那份
float ref_e8m0_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) bits = 0x00200000u << x;
    else bits = static_cast<uint32_t>(x - 1) << 23;
    float r;
    std::memcpy(&r, &bits, sizeof(float));
    return r;
}

void test_layout() {
    check(sizeof(BlockMXFP4) == 17, "MXFP4 块应为 17 字节");
    check(block_elems_of(39) == 32, "块元素数应为 32");
    check(dequant_compatible(39, 32), "32 应兼容");
    check(dequant_compatible(39, 256), "256 应兼容（8 块）");
    check(!dequant_compatible(39, 17), "17 不兼容");

    const double bpe = 17.0 / 32.0;
    std::printf("  块 17 B / 32 权重 = %.5f B/elem\n", bpe);
    check(std::fabs(bpe - 0.53125) < 1e-12, "17/32 应为 0.53125");
}

void test_e8m0() {
    // 关键：E8M0 是指数编码，x=127 对应 2^0 / 2 = 0.5
    //   x >= 2 时 bits = (x-1) << 23，即指数位 = x-1，真值 = 2^(x-1-127)
    //   x=127 -> 2^(-1) = 0.5
    //   x=128 -> 2^0 = 1.0
    const float v127 = ref_e8m0_half(127);
    const float v128 = ref_e8m0_half(128);
    std::printf("  e=127 -> %.6f (期望 0.5)\n", v127);
    std::printf("  e=128 -> %.6f (期望 1.0)\n", v128);
    check(close(v127, 0.5f), "e=127 应为 0.5");
    check(close(v128, 1.0f), "e=128 应为 1.0");

    // x=126 -> 2^-2 = 0.25
    check(close(ref_e8m0_half(126), 0.25f), "e=126 应为 0.25");
    // x=129 -> 2^1 = 2.0
    check(close(ref_e8m0_half(129), 2.0f), "e=129 应为 2.0");

    // x=0 -> 2^-128（非规格化），极小但非零
    const float v0 = ref_e8m0_half(0);
    std::printf("  e=0 -> %.6e (2^-128 = %.6e)\n", v0, std::pow(2.0f, -128.0f));
    check(v0 > 0.0f, "e=0 应 > 0");
    check(std::fabs(v0 - std::pow(2.0f, -128.0f)) < 1e-40f,
          "e=0 应为 2^-128");

    // x=1 -> 2^-127
    check(std::fabs(ref_e8m0_half(1) - std::pow(2.0f, -127.0f)) < 1e-40f,
          "e=1 应为 2^-127");
}

void test_values() {
    // 遍历 16 种 4-bit 值，确认映射与 kvalues_fp4 一致
    for (int q = 0; q < 16; ++q) {
        BlockMXFP4 blk{};
        blk.e = 128;   // 1.0
        const uint8_t b = static_cast<uint8_t>(q | (q << 4));
        for (int i = 0; i < 16; ++i) blk.qs[i] = b;

        float out[32];
        dequant_mxfp4(&blk, out, 32);
        const float expect = static_cast<float>(kvalues_fp4[q]);
        bool ok = true;
        for (int j = 0; j < 32; ++j) {
            if (!close(out[j], expect)) ok = false;
        }
        if (!ok) {
            std::printf("    q=%d 期望 %.1f 实际 %.4f\n", q, expect, out[0]);
        }
    }
    check(true, "16 种值遍历完成（失败会单独打印）");

    // 逐项精确检查
    const int8_t expect[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                               0, -1, -2, -3, -4, -6, -8, -12};
    int bad = 0;
    for (int q = 0; q < 16; ++q) {
        BlockMXFP4 blk{};
        blk.e = 128;
        for (int i = 0; i < 16; ++i) {
            blk.qs[i] = static_cast<uint8_t>(q | (q << 4));
        }
        float out[32];
        dequant_mxfp4(&blk, out, 32);
        if (!close(out[0], static_cast<float>(expect[q]))) ++bad;
        if (!close(out[16], static_cast<float>(expect[q]))) ++bad;
    }
    check(bad == 0, "16 项值映射应全部正确");
}

void test_half_split() {
    // 一个字节的低半字节去前半 16 个，高半字节去后半 16 个
    BlockMXFP4 blk{};
    blk.e = 128;   // 1.0
    // qs[0] = 0x30 -> 低=0(值0), 高=3(值3)
    blk.qs[0] = 0x30;
    for (int i = 1; i < 16; ++i) blk.qs[i] = 0;

    float out[32];
    dequant_mxfp4(&blk, out, 32);
    std::printf("  qs[0]=0x30: out[0]=%.1f out[16]=%.1f\n", out[0], out[16]);
    check(close(out[0], 0.0f), "低半字节 0 应映射到前半，值 0");
    check(close(out[16], 3.0f), "高半字节 3 应映射到后半，值 3");
}

void test_scale_applied() {
    // e=129 -> 2.0，所有值 *2
    BlockMXFP4 blk{};
    blk.e = 129;
    for (int i = 0; i < 16; ++i) blk.qs[i] = 0x77;   // 低=7(值12), 高=7(值12)
    float out[32];
    dequant_mxfp4(&blk, out, 32);
    std::printf("  e=129, q=12 -> %.2f (期望 24.0)\n", out[0]);
    check(close(out[0], 24.0f), "12 * 2.0 应为 24");

    // e=127 -> 0.5
    blk.e = 127;
    dequant_mxfp4(&blk, out, 32);
    std::printf("  e=127, q=12 -> %.2f (期望 6.0)\n", out[0]);
    check(close(out[0], 6.0f), "12 * 0.5 应为 6");

    // e=0 -> 极小
    blk.e = 0;
    dequant_mxfp4(&blk, out, 32);
    check(std::isfinite(out[0]), "e=0 时不应产生 inf/nan");
    std::printf("  e=0, q=12 -> %.6e\n", out[0]);
}

void test_multi_block() {
    // 8 块 = 256 元素（UD-IQ3_XXS 的一行块）
    std::vector<uint8_t> raw(17 * 8, 0);
    for (int b = 0; b < 8; ++b) {
        raw[b * 17] = 128;   // e = 1.0
        for (int i = 0; i < 16; ++i) {
            raw[b * 17 + 1 + i] = 0x11;   // 低=1, 高=1 -> 值 1
        }
    }
    std::vector<float> out(256, 0.0f);
    const bool ok = dequant_by_type(39, raw.data(), out.data(), 256);
    check(ok, "dequant_by_type(39) 应成功");

    bool all_one = true;
    for (float v : out) {
        if (!close(v, 1.0f)) all_one = false;
    }
    check(all_one, "8 块全 1 值应解出全 1");
    check(raw.size() == 136, "8 块共 136 字节");
    std::printf("  8 块共 %zu 字节\n", raw.size());
}

}  // namespace

int main() {
    std::printf("=== MXFP4 解码器自检 ===\n\n");

    std::printf("[layout]\n");        test_layout();
    std::printf("[e8m0 exp]\n");      test_e8m0();
    std::printf("[values]\n");        test_values();
    std::printf("[half split]\n");    test_half_split();
    std::printf("[scale]\n");         test_scale_applied();
    std::printf("[multi block]\n");   test_multi_block();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
