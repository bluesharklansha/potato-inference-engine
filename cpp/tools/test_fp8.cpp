// ============================================================================
// test_fp8.cpp -- E4M3 / E5M2 编解码自检
//
// 重点验证 E4M3 的两个反直觉之处：
//   1. 阶码全 1（15）**不是** inf，而是正常数值
//   2. 只有 0x7F / 0xFF 是 NaN
// 这两点是写解码器时最容易搞错的地方。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>

#include "fp8.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool near(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

void test_e4m3_specials() {
    // 0x00 = +0, 0x80 = -0
    check(e4m3_to_f32(0x00) == 0.0f, "0x00 应为 +0");
    check(e4m3_to_f32(0x80) == 0.0f, "0x80 应为 -0");

    // 0x38 = 1.0（exp=7 是 bias，mant=0）
    check(near(e4m3_to_f32(0x38), 1.0f, 1e-6f), "0x38 应为 1.0");

    // 0xB8 = -1.0
    check(near(e4m3_to_f32(0xB8), -1.0f, 1e-6f), "0xB8 应为 -1.0");

    // 0x3C = 1.5（mant=0b100=4/8）
    check(near(e4m3_to_f32(0x3C), 1.5f, 1e-6f), "0x3C 应为 1.5");

    // 0x3E = 1.75
    check(near(e4m3_to_f32(0x3E), 1.75f, 1e-6f), "0x3E 应为 1.75");

    // 0x7E = 448（E4M3 的最大值）
    check(near(e4m3_to_f32(0x7E), 448.0f, 1e-3f),
          "0x7E 应为 448（E4M3 最大值），实际 " +
              std::to_string(e4m3_to_f32(0x7E)));

    // ★ 0x78 = 256（exp=15 但 mant=0，**不是 inf**）
    check(near(e4m3_to_f32(0x78), 256.0f, 1e-3f),
          "0x78 应为 256（阶码全 1 但是正常数），实际 " +
              std::to_string(e4m3_to_f32(0x78)));
    check(std::isfinite(e4m3_to_f32(0x78)),
          "0x78 必须是有限值（E4M3 没有 inf）");

    // ★ 0x7F = NaN
    check(std::isnan(e4m3_to_f32(0x7F)), "0x7F 应为 NaN");
    check(std::isnan(e4m3_to_f32(0xFF)), "0xFF 应为 NaN");

    // 非正规：0x01 = 2^-9
    check(near(e4m3_to_f32(0x01), 0.001953125f, 1e-6f),
          "0x01 应为 2^-9");
    // 0x07 = 7 * 2^-9
    check(near(e4m3_to_f32(0x07), 7.0f * 0.001953125f, 1e-6f),
          "0x07 应为 7*2^-9");
}

void test_e4m3_roundtrip() {
    // 一批可精确表示的值，编码再解码应完全还原
    const float exact[] = {
        0.0f, 1.0f, -1.0f, 1.5f, -1.5f, 1.75f, 2.0f, 4.0f, 0.5f,
        0.25f, 0.125f, 448.0f, -448.0f, 256.0f, 128.0f, 64.0f
    };
    int bad = 0;
    for (float v : exact) {
        const uint8_t b = f32_to_e4m3(v);
        const float back = e4m3_to_f32(b);
        if (!near(back, v, 1e-6f)) {
            if (bad < 5) {
                std::printf("    %g -> 0x%02X -> %g\n", v, b, back);
            }
            ++bad;
        }
    }
    check(bad == 0, "可精确表示的值往返应无损，失配 " +
                        std::to_string(bad));

    // 一般值的相对误差应在 1/16 以内（3 位尾数）
    int bad2 = 0;
    for (int i = 1; i <= 100; ++i) {
        const float v = static_cast<float>(i) * 0.37f;
        const uint8_t b = f32_to_e4m3(v);
        const float back = e4m3_to_f32(b);
        const float rel = std::fabs(back - v) / std::fabs(v);
        if (rel > 0.07f) ++bad2;   // 3 位尾数理论最大相对误差约 6.25%
    }
    check(bad2 == 0, "一般值相对误差应 < 7%，超标的 " +
                         std::to_string(bad2) + " 个");
}

void test_e4m3_saturation() {
    // 超出范围应饱和到 448，不是 inf
    check(f32_to_e4m3(1000.0f) == 0x7E, "1000 应饱和到 0x7E(448)");
    check(f32_to_e4m3(-1000.0f) == 0xFE, "-1000 应饱和到 0xFE(-448)");
    check(f32_to_e4m3(1e30f) == 0x7E, "1e30 应饱和到 0x7E");
    check(near(e4m3_to_f32(f32_to_e4m3(1000.0f)), 448.0f, 1e-3f),
          "饱和后解码应为 448");

    // 极小值应下溢到 0
    check(f32_to_e4m3(1e-10f) == 0x00, "1e-10 应下溢到 +0");
    check(f32_to_e4m3(-1e-10f) == 0x80, "-1e-10 应下溢到 -0");

    // NaN 输入
    check(f32_to_e4m3(std::nanf("")) == 0x7F, "NaN 应编码为 0x7F");
}

void test_e5m2() {
    // 0x3C = 1.0（exp=15 是 bias，mant=0）
    check(near(e5m2_to_f32(0x3C), 1.0f, 1e-6f), "0x3C 应为 1.0");
    check(near(e5m2_to_f32(0x40), 2.0f, 1e-6f), "0x40 应为 2.0");
    check(near(e5m2_to_f32(0xBC), -1.0f, 1e-6f), "0xBC 应为 -1.0");

    // E5M2 有 inf 和 NaN（与 IEEE 同构）
    check(std::isinf(e5m2_to_f32(0x7C)), "0x7C 应为 +inf");
    check(std::isinf(e5m2_to_f32(0xFC)), "0xFC 应为 -inf");
    check(std::isnan(e5m2_to_f32(0x7D)), "0x7D 应为 NaN");

    // 往返
    const float exact[] = {0.0f, 1.0f, -1.0f, 2.0f, 0.5f, 0.25f, 4.0f, -8.0f};
    int bad = 0;
    for (float v : exact) {
        const uint8_t b = f32_to_e5m2(v);
        if (!near(e5m2_to_f32(b), v, 1e-6f)) {
            if (bad < 3) std::printf("    %g -> 0x%02X -> %g\n", v, b,
                                     e5m2_to_f32(b));
            ++bad;
        }
    }
    check(bad == 0, "E5M2 精确值往返应无损，失配 " + std::to_string(bad));

    // 溢出到 inf
    check(std::isinf(e5m2_to_f32(f32_to_e5m2(1e10f))),
          "1e10 应溢出到 inf");
}

void test_exhaustive_e4m3() {
    // 遍历全部 256 个编码，验证解码不崩、且往返一致
    int roundtrip_ok = 0;
    int roundtrip_bad = 0;
    for (int i = 0; i < 256; ++i) {
        const uint8_t b = static_cast<uint8_t>(i);
        const float v = e4m3_to_f32(b);
        if (std::isnan(v)) {
            // NaN 编码回去应仍是 NaN
            if (std::isnan(e4m3_to_f32(f32_to_e4m3(v)))) ++roundtrip_ok;
            else ++roundtrip_bad;
            continue;
        }
        const uint8_t b2 = f32_to_e4m3(v);
        // 注意 0x00/0x80（正负零）编码可能归一，允许
        if (b2 == b || (v == 0.0f && (b2 == 0x00 || b2 == 0x80))) {
            ++roundtrip_ok;
        } else {
            if (roundtrip_bad < 5) {
                std::printf("    0x%02X -> %g -> 0x%02X\n", b, v, b2);
            }
            ++roundtrip_bad;
        }
    }
    std::printf("  全部 256 编码: 往返一致 %d, 不一致 %d\n", roundtrip_ok,
                roundtrip_bad);
    check(roundtrip_bad == 0,
          "E4M3 全部 256 个编码的往返应一致，不一致 " +
              std::to_string(roundtrip_bad));
}

void test_monotonic() {
    // E4M3 的正数编码应随数值单调递增（相邻编码解码值不递减）
    float prev = e4m3_to_f32(0x00);
    int bad = 0;
    for (int i = 1; i <= 0x7E; ++i) {
        const float cur = e4m3_to_f32(static_cast<uint8_t>(i));
        if (cur < prev) {
            if (bad < 3) {
                std::printf("    0x%02X: %g < prev %g\n", i, cur, prev);
            }
            ++bad;
        }
        prev = cur;
    }
    check(bad == 0, "E4M3 正数编码应单调递增，违例 " + std::to_string(bad));
}

}  // namespace

int main() {
    std::printf("=== E4M3 / E5M2 编解码自检 ===\n\n");

    std::printf("[E4M3 specials]\n");   test_e4m3_specials();
    std::printf("[E4M3 roundtrip]\n");  test_e4m3_roundtrip();
    std::printf("[E4M3 saturation]\n"); test_e4m3_saturation();
    std::printf("[E4M3 exhaustive]\n"); test_exhaustive_e4m3();
    std::printf("[E4M3 monotonic]\n");  test_monotonic();
    std::printf("[E5M2]\n");            test_e5m2();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
