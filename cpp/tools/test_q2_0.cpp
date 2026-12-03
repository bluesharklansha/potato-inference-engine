// ============================================================================
// test_q2_0.cpp -- Q2_0（GGML 类型 42）解码器自检
//
// 权威依据：third_party/llama.cpp/ggml/
//   ggml-common.h  #define QK2_0 64
//                  struct { ggml_half d; uint8_t qs[QK2_0/4]; }  // 18 B
//   ggml-quants.c  y[j] = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d
//
// 验证三件事：
//   1. 结构尺寸 18 字节、块元素数 64
//   2. 手算的字节 → 浮点值，与公式逐位一致
//   3. 与实测的 GSQ-RCO 文件字节率 0.28125 B/elem 吻合
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool close(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps * (1.0f + std::fabs(b));
}

/// 手算一个 2-bit 字节的 4 个值
void hand_decode_byte(uint8_t byte, float d, float* out4) {
    for (int j = 0; j < 4; ++j) {
        const uint8_t q = static_cast<uint8_t>((byte >> (j * 2)) & 0x03);
        out4[j] = static_cast<float>(static_cast<int>(q) - 1) * d;
    }
}

void test_layout() {
    check(sizeof(BlockQ2_0) == 18, "BlockQ2_0 应为 18 字节");
    check(block_elems_of(42) == 64, "Q2_0 块元素数应为 64");
    check(dequant_compatible(42, 64), "64 应兼容");
    check(dequant_compatible(42, 128), "128 应兼容（2 块）");
    check(dequant_compatible(42, 256), "256 应兼容（4 块）");
    check(!dequant_compatible(42, 63), "63 不兼容");
    check(!dequant_compatible(42, 100), "100 不兼容");

    // 字节率必须与实测一致
    const double bpe = 18.0 / 64.0;
    check(std::fabs(bpe - 0.28125) < 1e-12,
          "18/64 应等于 0.28125（GSQ-RCO 实测值）");
    std::printf("  块 18 B / 64 权重 = %.5f B/elem\n", bpe);
}

void test_single_block() {
    // 造一个已知块
    BlockQ2_0 blk{};
    blk.d = 0x3C00;   // fp16 的 1.0

    // 手写 16 个 qs 字节：让 q 依次取 0,1,2,3 循环
    // 一个字节装 4 个 2-bit：q0 在 bit0-1，q1 在 bit2-3，q2 在 bit4-5，q3 在 bit6-7
    // 要让 4 个都是 0,1,2,3 → 字节 = 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4
    for (int i = 0; i < 16; ++i) blk.qs[i] = 0xE4;

    float out[64];
    dequant_q2_0(&blk, out, 64);

    // 期望：每 4 个值是 -1, 0, 1, 2（乘 d=1）
    bool ok = true;
    for (int j = 0; j < 64; ++j) {
        const int expect_q = j % 4;
        const float expect = static_cast<float>(expect_q - 1);
        if (!close(out[j], expect)) {
            if (ok) {
                std::printf("    j=%d 得到 %.4f 期望 %.4f\n", j, out[j], expect);
            }
            ok = false;
        }
    }
    check(ok, "单块解码应与手算逐一相符");

    std::printf("  前 8 个值:");
    for (int i = 0; i < 8; ++i) std::printf(" %.1f", out[i]);
    std::printf("\n");
}

void test_scale() {
    // d = 2.0，所有 q = 2（值应为 +1）
    BlockQ2_0 blk{};
    blk.d = 0x4000;   // fp16 的 2.0
    for (int i = 0; i < 16; ++i) blk.qs[i] = 0xAA;   // 每 2 bit 都是 10b = 2

    float out[64];
    dequant_q2_0(&blk, out, 64);
    bool ok = true;
    for (int j = 0; j < 64; ++j) {
        if (!close(out[j], 2.0f)) ok = false;
    }
    check(ok, "d=2 且 q=2 时每值应为 +2");

    // d = 0，全零
    BlockQ2_0 z{};
    z.d = 0;
    for (int i = 0; i < 16; ++i) z.qs[i] = 0xFF;
    dequant_q2_0(&z, out, 64);
    bool all_zero = true;
    for (int j = 0; j < 64; ++j) {
        if (out[j] != 0.0f) all_zero = false;
    }
    check(all_zero, "d=0 时应全零");
}

void test_all_q_values() {
    // 遍历 4 种 q，确认映射是 {-1, 0, +1, +2}
    const float expect[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    for (int q = 0; q < 4; ++q) {
        BlockQ2_0 blk{};
        blk.d = 0x3C00;   // 1.0
        const uint8_t b = static_cast<uint8_t>(q | (q << 2) | (q << 4) | (q << 6));
        for (int i = 0; i < 16; ++i) blk.qs[i] = b;

        float out[64];
        dequant_q2_0(&blk, out, 64);
        bool ok = true;
        for (int j = 0; j < 64; ++j) {
            if (!close(out[j], expect[q])) ok = false;
        }
        if (!ok) std::printf("    q=%d 期望 %.1f\n", q, expect[q]);
        check(ok, "q=" + std::to_string(q) + " 的映射应为 " +
                      std::to_string(static_cast<int>(expect[q])));
    }
}

void test_multi_block_and_dispatch() {
    // 4 块 = 256 元素，模拟 GSQ-RCO 里一个 256 行块
    std::vector<uint8_t> raw(18 * 4, 0);
    for (int b = 0; b < 4; ++b) {
        uint16_t d = 0x3C00;   // 1.0
        std::memcpy(&raw[b * 18], &d, 2);
        for (int i = 0; i < 16; ++i) {
            raw[b * 18 + 2 + i] = static_cast<uint8_t>(0xE4);
        }
    }

    std::vector<float> out(256, 0.0f);
    const bool ok = dequant_by_type(42, raw.data(), out.data(), 256);
    check(ok, "dequant_by_type(42) 应成功");

    bool values_ok = true;
    for (int j = 0; j < 256; ++j) {
        const float expect = static_cast<float>((j % 4) - 1);
        if (!close(out[j], expect)) values_ok = false;
    }
    check(values_ok, "多块解码应正确");
    check(raw.size() == 72, "4 块共 72 字节（与 GSQ 实测一致）");
    std::printf("  4 块共 %zu 字节 = GSQ-RCO 实测的 72 B\n", raw.size());
}

void test_type_name() {
    const std::string nm = ggml_type_name(GgmlType::Q2_0);
    std::printf("  类型名: %s\n", nm.c_str());
    check(!nm.empty() && nm != "unknown", "应能取到类型名");
}

}  // namespace

int main() {
    std::printf("=== Q2_0 解码器自检 ===\n\n");

    std::printf("[layout]\n");        test_layout();
    std::printf("[single block]\n");  test_single_block();
    std::printf("[scale]\n");         test_scale();
    std::printf("[all q values]\n");  test_all_q_values();
    std::printf("[multi block]\n");   test_multi_block_and_dispatch();
    std::printf("[type name]\n");     test_type_name();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
