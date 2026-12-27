// probe_ops_fp8.cpp -- E4M3 编解码逐位对拍 + act_quant 计时
//
// 参考实现 = 改动前 fp8.cpp 的逐字复制（std::pow / std::frexp / std::lround）。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "act_quant.hpp"
#include "fp8.hpp"

namespace {

float ref_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float v;
    if (exp == 0) {
        v = static_cast<float>(mant) / 8.0f *
            std::pow(2.0f, static_cast<float>(1 - 7));
    } else {
        v = (1.0f + static_cast<float>(mant) / 8.0f) *
            std::pow(2.0f, static_cast<float>(static_cast<int>(exp) - 7));
    }
    return sign ? -v : v;
}

uint8_t ref_f32_to_e4m3(float v) {
    if (std::isnan(v)) return 0x7Fu;
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits & 0x80000000u) ? 1u : 0u;
    const float a = std::fabs(v);
    if (a >= 448.0f) return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    if (a < 0.001953125f / 2.0f) return static_cast<uint8_t>(sign << 7);
    if (a < 0.015625f) {
        uint32_t mant =
            static_cast<uint32_t>(std::lround(a / 0.001953125f));
        if (mant > 7) mant = 7;
        return static_cast<uint8_t>((sign << 7) | mant);
    }
    int e = 0;
    float m = std::frexp(a, &e);
    int exp_field = e - 1 + 7;
    if (exp_field <= 0) {
        const float scaled = a / 0.001953125f;
        uint32_t mant = static_cast<uint32_t>(std::lround(scaled));
        if (mant > 7) mant = 7;
        return static_cast<uint8_t>((sign << 7) | mant);
    }
    if (exp_field > 0x0F) exp_field = 0x0F;
    float frac = (m * 2.0f) - 1.0f;
    uint32_t mant = static_cast<uint32_t>(std::lround(frac * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++exp_field;
        if (exp_field > 0x0F) {
            return static_cast<uint8_t>((sign << 7) | 0x7Eu);
        }
    }
    return static_cast<uint8_t>((sign << 7) |
                                (static_cast<uint32_t>(exp_field) << 3) | mant);
}

void ref_act_quant(float* x, int32_t n, int32_t block) {
    constexpr float kFp8Max = 448.0f;
    constexpr float kInv = 1.0f / kFp8Max;
    for (int32_t base = 0; base + block <= n; base += block) {
        float* p = x + base;
        float amax = 0.0f;
        for (int32_t i = 0; i < block; ++i) {
            const float v = std::fabs(p[i]);
            if (v > amax) amax = v;
        }
        if (amax < 1e-4f) amax = 1e-4f;
        float s = amax * kInv;
        s = std::exp2(std::ceil(std::log2(s)));
        const float inv_s = 1.0f / s;
        for (int32_t i = 0; i < block; ++i) {
            float q = p[i] * inv_s;
            if (q > kFp8Max) q = kFp8Max;
            if (q < -kFp8Max) q = -kFp8Max;
            const float dq = ref_e4m3_to_f32(ref_f32_to_e4m3(q));
            p[i] = dq * s;
        }
    }
}

uint32_t fbits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

uint64_t g_rng = 0x1234abcd9876fedcull;
uint32_t rnd32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 32);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        }
    }

    // 1) 全部 256 个 byte：解码逐位 + 再编码
    int bad_dec = 0, bad_enc = 0;
    for (int b = 0; b < 256; ++b) {
        const float f_old = ref_e4m3_to_f32(static_cast<uint8_t>(b));
        const float f_new = dsv41::e4m3_to_f32(static_cast<uint8_t>(b));
        if (fbits(f_old) != fbits(f_new)) {
            if (bad_dec < 6) {
                std::printf("  dec mismatch b=0x%02x old=%.9g new=%.9g\n", b,
                            f_old, f_new);
            }
            ++bad_dec;
        }
        const uint8_t e_old = ref_f32_to_e4m3(f_new);
        const uint8_t e_new = dsv41::f32_to_e4m3(f_new);
        if (e_old != e_new) {
            if (bad_enc < 6) {
                std::printf("  enc mismatch roundtrip b=0x%02x old=0x%02x new=0x%02x\n",
                            b, e_old, e_new);
            }
            ++bad_enc;
        }
    }

    // 2) 边界与随机 float 编码逐位
    std::vector<float> vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 448.0f, -448.0f, 449.0f, 1e30f, -1e30f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        0.0009765625f, -0.0009765625f,
        0.0009765625f * 1.0000001f, 0.015625f, 0.0156249f, 0.0156251f,
        464.0f, 447.9999f, 7.5f, 0.001953125f * 0.5f, 0.001953125f * 7.5f,
        0.001953125f * 6.5f};
    for (int i = 0; i < 2000000; ++i) {
        const uint32_t r = rnd32();
        // 覆盖全部指数，并偏向小绝对值（归一化/非正规边界）
        float f;
        uint32_t bits = r;
        if ((i & 3) == 0) bits = (r & 0x807FFFFFu) | (0x3A000000u + ((r >> 20) % 0x06000000u));
        std::memcpy(&f, &bits, 4);
        vals.push_back(f);
    }
    int bad_rand = 0;
    for (float f : vals) {
        const uint8_t e_old = ref_f32_to_e4m3(f);
        const uint8_t e_new = dsv41::f32_to_e4m3(f);
        if (e_old != e_new) {
            if (bad_rand < 10) {
                std::printf("  rand mismatch f=%.9g bits=0x%08x old=0x%02x new=0x%02x\n",
                            f, fbits(f), e_old, e_new);
            }
            ++bad_rand;
        }
    }
    std::printf("e4m3 decode bad=%d/256  encode(roundtrip) bad=%d/256  "
                "encode(2M rand) bad=%d  nan_bits old/new=0x%08x/0x%08x\n",
                bad_dec, bad_enc, bad_rand,
                fbits(ref_e4m3_to_f32(0x7F)),
                fbits(dsv41::e4m3_to_f32(0x7F)));

    // 3) act_quant：输出逐位 + ABBA 计时（与 wo_a 每层 32768 元素同形）
    const int32_t n = 32768;
    std::vector<float> x0(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        x0[static_cast<size_t>(i)] =
            (static_cast<float>(rnd32() >> 8) / 16777216.0f - 0.5f) * 4.0f;
    }
    std::vector<float> xr = x0, xn = x0;
    ref_act_quant(xr.data(), n, 32);
    dsv41::act_quant_dequant_inplace(xn.data(), n, 32, true);
    int bad_act = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (fbits(xr[static_cast<size_t>(i)]) !=
            fbits(xn[static_cast<size_t>(i)])) {
            if (bad_act < 4) {
                std::printf("  act mismatch i=%d old=%.9g new=%.9g\n", i,
                            xr[static_cast<size_t>(i)],
                            xn[static_cast<size_t>(i)]);
            }
            ++bad_act;
        }
    }
    using Clock = std::chrono::steady_clock;
    std::vector<double> tr, tn;
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        ref_act_quant(xr.data(), n, 32);
        tr.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        xr = x0;
        t0 = Clock::now();
        dsv41::act_quant_dequant_inplace(xn.data(), n, 32, true);
        tn.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        xn = x0;
    }
    std::sort(tr.begin(), tr.end());
    std::sort(tn.begin(), tn.end());
    std::printf("act_quant(32768) bad=%d  old_med_us=%.1f  new_med_us=%.1f  ratio=%.1fx\n",
                bad_act, tr[tr.size() / 2], tn[tn.size() / 2],
                tr[tr.size() / 2] / (tn[tn.size() / 2] + 1e-9));
    return (bad_dec || bad_enc || bad_rand || bad_act) ? 1 : 0;
}
