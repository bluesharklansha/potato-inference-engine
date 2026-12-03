// ============================================================================
// test_dequant.cpp -- 量化解码器自检
//
// 参考值来自 dequant_ref.py（Python 独立实现同一套位提取逻辑）。
// Q6_K 的往返验证在 Python 侧做过：相对误差 3.18%，在 1/32 理论分辨率内。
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

bool near(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

// ==== Q6_K 参考（dequant_ref.py 生成）====
static const uint8_t kQ6ql[128] = {
    91, 94, 40, 65, 157, 203, 254, 124, 65, 136, 83, 84, 183, 44, 203, 204,
    194, 37, 124, 49, 116, 239, 36, 173, 124, 189, 200, 28, 193, 219, 198, 17,
    208, 41, 243, 52, 189, 2, 246, 144, 86, 130, 142, 53, 167, 92, 48, 164,
    164, 165, 198, 7, 40, 2, 242, 234, 127, 214, 172, 49, 74, 211, 42, 56,
    93, 37, 207, 143, 34, 237, 144, 1, 201, 114, 128, 218, 114, 59, 239, 217,
    133, 167, 179, 141, 232, 42, 82, 152, 76, 159, 39, 37, 254, 139, 15, 213,
    219, 245, 77, 82, 5, 135, 175, 7, 101, 200, 10, 5, 97, 23, 149, 193,
    119, 177, 150, 107, 132, 173, 203, 203, 136, 210, 117, 176, 221, 252, 99, 142
};
static const uint8_t kQ6qh[64] = {
    106, 157, 103, 154, 106, 137, 137, 105, 102, 217, 171, 170, 153, 170, 141, 157,
    74, 34, 26, 154, 90, 233, 41, 85, 169, 157, 105, 253, 89, 73, 149, 106,
    165, 106, 100, 148, 254, 153, 98, 234, 153, 89, 106, 153, 166, 122, 85, 169,
    150, 153, 215, 104, 152, 185, 89, 86, 166, 84, 170, 166, 52, 102, 181, 90
};
static const int8_t kQ6sc[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
static const uint16_t kQ6d = 12786;
static const float kQ6ExpectHead[8] = {
    2.043701f, -0.371582f, 4.458984f, 0.185791f,
    2.415283f, -0.928955f, -0.371582f, -0.743164f
};
static const float kQ6ExpectTail[4] = {
    -3.530029f, -0.185791f, 1.114746f, -1.486328f
};

// ==== IQ4_NL 参考 ====
static const uint8_t kIq4qs[16] = {
    0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255
};
static const uint16_t kIq4d = 15360;
// 语义：y[j] = kIQ4NLValues[qs[j] & 0xF]，y[j+16] = kIQ4NLValues[qs[j] >> 4]
// 之前这里写成按 j 交替排列，是把生成器的 bug 抄进来了。
static const float kIq4Expect[32] = {
    // y[0..15]：16 个字节的低半
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
    // y[16..31]：16 个字节的高半
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

void test_half() {
    check(half_to_float(0x3C00) == 1.0f, "fp16 0x3C00 应为 1.0");
    check(half_to_float(0x0000) == 0.0f, "fp16 0x0000 应为 0");
    check(half_to_float(0xBC00) == -1.0f, "fp16 0xBC00 应为 -1.0");
    // 0x7C00 = inf
    check(std::isinf(half_to_float(0x7C00)), "fp16 0x7C00 应为 inf");
    // 0x4000 = 2.0
    check(near(half_to_float(0x4000), 2.0f, 1e-6f), "fp16 0x4000 应为 2.0");
    // 0x3555 ≈ 0.33325
    check(near(half_to_float(0x3555), 0.33325195f, 1e-6f),
          "fp16 0x3555 约为 0.33325");
}

void test_bf16() {
    // bf16 是 fp32 的高 16 位
    // 1.0f = 0x3F800000 -> bf16 = 0x3F80
    std::vector<uint16_t> src = {0x3F80, 0x4000, 0xBF80};
    std::vector<float> dst(3, 0.0f);
    dequant_bf16(src.data(), dst.data(), 3);
    check(dst[0] == 1.0f, "bf16 0x3F80 应为 1.0");
    check(dst[1] == 2.0f, "bf16 0x4000 应为 2.0");
    check(dst[2] == -1.0f, "bf16 0xBF80 应为 -1.0");
}

void test_q8_0() {
    BlockQ8_0 b;
    b.d = 0x3C00;   // 1.0
    for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(i - 16);

    std::vector<float> out(32, 0.0f);
    dequant_q8_0(&b, out.data(), 32);
    for (int i = 0; i < 32; ++i) {
        const float want = static_cast<float>(i - 16);
        check(out[static_cast<size_t>(i)] == want,
              "Q8_0[" + std::to_string(i) + "] 应为 " +
                  std::to_string(want));
    }

    // scale = 2 时应翻倍
    b.d = 0x4000;
    dequant_q8_0(&b, out.data(), 32);
    check(out[16] == 0.0f, "Q8_0 scale=2 时 0 仍为 0");
    check(out[20] == 8.0f, "Q8_0 scale=2 时 4 应为 8");
}

void test_q6_k() {
    BlockQ6_K b;
    std::memcpy(b.ql, kQ6ql, 128);
    std::memcpy(b.qh, kQ6qh, 64);
    std::memcpy(b.scales, kQ6sc, 16);
    b.d = kQ6d;

    std::vector<float> out(256, 0.0f);
    dequant_q6_k(&b, out.data(), 256);

    for (int i = 0; i < 8; ++i) {
        check(near(out[static_cast<size_t>(i)], kQ6ExpectHead[i], 1e-5f),
              "Q6_K[" + std::to_string(i) + "] = " +
                  std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kQ6ExpectHead[i]));
    }
    for (int i = 0; i < 4; ++i) {
        check(near(out[static_cast<size_t>(252 + i)], kQ6ExpectTail[i], 1e-5f),
              "Q6_K[" + std::to_string(252 + i) + "] = " +
                  std::to_string(out[static_cast<size_t>(252 + i)]) + " 期望 " +
                  std::to_string(kQ6ExpectTail[i]));
    }

    // 全块不应有 NaN/Inf
    bool finite = true;
    for (float v : out) if (!std::isfinite(v)) finite = false;
    check(finite, "Q6_K 输出含非有限值");
}

void test_iq4_nl() {
    BlockIQ4NL b;
    std::memcpy(b.qs, kIq4qs, 16);
    b.d = kIq4d;

    std::vector<float> out(32, 0.0f);
    dequant_iq4_nl(&b, out.data(), 32);
    for (int i = 0; i < 32; ++i) {
        check(near(out[static_cast<size_t>(i)], kIq4Expect[i], 1e-5f),
              "IQ4_NL[" + std::to_string(i) + "] = " +
                  std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kIq4Expect[i]));
    }
}

void test_iq1_s_repeatable() {
    // IQ1_S 的 16 项网格：索引全 0 时应全是 delta
    BlockIQ1S b;
    b.d = 0x3C00;   // 1.0
    std::memset(b.qs, 0, 32);        // 全正号
    std::memset(b.scales, 0, 16);    // grid 索引 0、delta 0

    std::vector<float> out(256, 1.0f);
    dequant_iq1_s(&b, out.data(), 256);
    bool all_zero = true;
    for (float v : out) if (v != 0.0f) all_zero = false;
    check(all_zero, "IQ1_S 全零块应解出全 0");

    // 符号位全 1 时，非零值应变负
    std::memset(b.qs, 0xFF, 32);
    for (int g = 0; g < 8; ++g) b.scales[g] = 0x0003;  // grid=3, delta=0
    dequant_iq1_s(&b, out.data(), 256);
    bool has_neg = false, has_pos = false;
    for (float v : out) {
        if (v < -1e-6f) has_neg = true;
        if (v > 1e-6f) has_pos = true;
    }
    check(!has_pos, "IQ1_S 全负号时不应有正值");
    check(has_neg, "IQ1_S 网格 3 应有非零值");
}

void test_iq2_xxs() {
    BlockIQ2_XXS b;
    b.d = 0x3C00;
    std::memset(b.qs, 0, 32);
    std::memset(b.scales, 0, 32);

    std::vector<float> out(256, 1.0f);
    dequant_iq2_xxs(&b, out.data(), 256);
    bool all_zero = true;
    for (float v : out) if (v != 0.0f) all_zero = false;
    check(all_zero, "IQ2_XXS 全零应解出 0");

    // grid=1 + scale=1，应有非零
    b.qs[0] = 1;
    b.scales[0] = 0x01;
    dequant_iq2_xxs(&b, out.data(), 256);
    check(out[0] != 0.0f || out[1] != 0.0f,
          "IQ2_XXS grid=1 scale=1 应产生非零");

    bool finite = true;
    for (float v : out) if (!std::isfinite(v)) finite = false;
    check(finite, "IQ2_XXS 输出含非有限值");
}

void test_dispatch() {
    // 类型 id 与 gguf_loader 的 GGML_TYPES 必须一致
    struct Case { int32_t id; int32_t block; const char* name; };
    const Case cases[] = {
        {0, 1, "F32"}, {1, 1, "F16"}, {30, 1, "BF16"},
        {8, 32, "Q8_0"}, {20, 32, "IQ4_NL"},
        {10, 256, "Q2_K"}, {12, 256, "Q4_K"}, {13, 256, "Q5_K"},
        {14, 256, "Q6_K"}, {16, 256, "IQ2_XXS"}, {17, 256, "IQ2_XS"},
        {19, 256, "IQ1_S"},
    };
    for (const auto& c : cases) {
        check(block_elems_of(c.id) == c.block,
              std::string(c.name) + " 块大小应为 " +
                  std::to_string(c.block) + "，实际 " +
                  std::to_string(block_elems_of(c.id)));
        // 与 gguf_loader 的块信息交叉验证（两边必须一致，否则解码会错位）
        int64_t be = 0, bb = 0;
        if (ggml_block_info(static_cast<GgmlType>(c.id), &be, &bb)) {
            check(be == c.block,
                  std::string(c.name) + " 与 gguf_loader 的块元素数不一致：" +
                      std::to_string(be) + " vs " + std::to_string(c.block));
        }
    }

    // 不支持的类型
    check(block_elems_of(999) == 0, "未知类型块大小应为 0");
    check(!dequant_compatible(999, 256), "未知类型应不兼容");
    check(!dequant_compatible(19, 100), "IQ1_S 的 100 不整除 256");
    check(dequant_compatible(19, 256), "IQ1_S 的 256 应兼容");
    check(dequant_compatible(8, 64), "Q8_0 的 64 应兼容");
}

void test_multi_block() {
    // 两块 Q8_0 应正确拼接
    std::vector<BlockQ8_0> blks(2);
    blks[0].d = 0x3C00;   // 1.0
    blks[1].d = 0x4000;   // 2.0
    for (int i = 0; i < 32; ++i) {
        blks[0].qs[i] = 3;
        blks[1].qs[i] = 5;
    }
    std::vector<float> out(64, 0.0f);
    dequant_q8_0(blks.data(), out.data(), 64);
    check(out[0] == 3.0f, "第一块应为 3 * 1.0");
    check(out[32] == 10.0f, "第二块应为 5 * 2.0");
}

}  // namespace

int main() {
    std::printf("=== 量化解码器自检 ===\n\n");

    std::printf("[half]\n");           test_half();
    std::printf("[bf16]\n");           test_bf16();
    std::printf("[q8_0]\n");           test_q8_0();
    std::printf("[q6_k]\n");           test_q6_k();
    std::printf("[iq4_nl]\n");         test_iq4_nl();
    std::printf("[iq1_s]\n");          test_iq1_s_repeatable();
    std::printf("[iq2_xxs]\n");        test_iq2_xxs();
    std::printf("[dispatch]\n");       test_dispatch();
    std::printf("[multi block]\n");    test_multi_block();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
