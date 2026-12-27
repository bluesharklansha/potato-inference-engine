// probe_ops_fp4.cpp -- FP4(e2m1) 量化-反量化 AVX2 探针
//
// 参考 = 改动前的标量实现（本文件内逐字复制：quant_e2m1 + fp4 标量块）。
// 候选 = dsv41::fp4_quant_dequant_inplace（act_quant_fp4.hpp，现已向量化）。
// 同进程逐位 memcmp + 计时。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "act_quant_fp4.hpp"
#include "fp8.hpp"

namespace {

float ref_quant_e2m1(float v) {
    static constexpr float kAbs[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                      2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(v);
    float best = kAbs[0];
    float bestd = std::fabs(a - kAbs[0]);
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(a - kAbs[i]);
        if (d < bestd) {
            bestd = d;
            best = kAbs[i];
        }
    }
    return (v < 0.0f) ? -best : best;
}

void ref_fp4_block(float* p, int32_t block, bool e8m0_scale) {
    constexpr float kFp4Max = 6.0f;
    constexpr float kAminE4M3 = 6.0f * (1.0f / 512.0f);
    const float kAmin = e8m0_scale ? 6.0f * std::ldexp(1.0f, -126)
                                   : kAminE4M3;
    float amax = 0.0f;
    for (int32_t i = 0; i < block; ++i) {
        const float v = std::fabs(p[i]);
        if (v > amax) amax = v;
    }
    if (amax < kAmin) amax = kAmin;
    const float s_raw = amax / kFp4Max;
    float s;
    if (e8m0_scale) {
        s = std::exp2(std::ceil(std::log2(s_raw)));
    } else {
        s = dsv41::e4m3_to_f32(dsv41::f32_to_e4m3(s_raw));
    }
    if (s == 0.0f) return;
    const float inv_s = 1.0f / s;
    for (int32_t i = 0; i < block; ++i) {
        float q = p[i] * inv_s;
        if (q > kFp4Max) q = kFp4Max;
        if (q < -kFp4Max) q = -kFp4Max;
        p[i] = ref_quant_e2m1(q) * s;
    }
}

void ref_fp4(float* x, int32_t n, int32_t block, bool e8m0_scale) {
    for (int32_t base = 0; base + block <= n; base += block) {
        ref_fp4_block(x + base, block, e8m0_scale);
    }
}

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint32_t rnd32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 32);
}
float rnd_unit() { return static_cast<float>(rnd32() >> 8) / 16777216.0f; }

int cmp_bits(const std::vector<float>& a, const std::vector<float>& b) {
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (bad < 6)
                std::printf("  mismatch i=%zu a=%.9g(0x%08x) b=%.9g(0x%08x)\n",
                            i, a[i], ua, b[i], ub);
            ++bad;
        }
    }
    return bad;
}

// 构造一个 e8m0 块：p[0]=6.0 使 s=1，其余为边界值/随机
float boundary_at(int i) {
    static const float mids[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f,
                                 1.5f, 1.75f, 2.0f, 2.5f, 3.0f, 3.5f,
                                 4.0f, 5.0f, 6.0f};
    const float m = mids[static_cast<size_t>(i) % (sizeof(mids) / 4)];
    float v = m;
    const int k = (i / 15) % 4;
    if (k == 1) v = std::nextafterf(m, 0.0f);
    if (k == 2) v = std::nextafterf(m, 8.0f);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = 15;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc)
            reps = std::atoi(argv[++i]);

    int total_bad = 0;
    // ---- 1. e8m0_scale：构造 s=1 的块测 e2m1 全部边界 + 随机 ----
    {
        const size_t total = 1u << 19;  // 512K
        std::vector<float> a(total), b;
        for (size_t base = 0; base < total; base += 32) {
            a[base] = 6.0f;  // 强制 s=1（e8m0）
            for (size_t i = 1; i < 32; ++i) {
                if ((base + i) % 4 == 0) {
                    a[base + i] = ((rnd32() & 1) ? -1.0f : 1.0f) *
                                  boundary_at(static_cast<int>((base + i)));
                } else {
                    const int e = -14 + static_cast<int>(rnd32() % 20);
                    const float mag = std::ldexp(0.5f + rnd_unit() * 0.5f, e);
                    a[base + i] = (rnd32() & 1) ? -mag : mag;
                }
            }
        }
        b = a;
        ref_fp4(a.data(), static_cast<int32_t>(total), 32, true);
        dsv41::fp4_quant_dequant_inplace(b.data(), static_cast<int32_t>(total), 32,
                                         true);
        const int bad = cmp_bits(a, b);
        total_bad += bad;
        std::printf("e8m0 (s=1 边界+随机) 512K: bad=%d %s\n", bad,
                    bad == 0 ? "BIT-EXACT" : "MISMATCH");
    }
    // ---- 2. 随机混合：e8m0 true / false，block 16/32 ----
    for (bool e8 : {false, true}) {
        for (int block : {16, 32}) {
            const size_t total = 1u << 19;
            std::vector<float> a(total), b;
            for (size_t i = 0; i < total; ++i) {
                const int e = -8 + static_cast<int>(rnd32() % 16);
                const float mag = std::ldexp(0.5f + rnd_unit(), e) *
                                  ((rnd32() % 16 == 0) ? 3.0f : 1.0f);
                a[i] = (rnd32() & 1) ? -mag : mag;
            }
            // 少量特殊块：NaN / inf（应走标量回退，仍逐位一致）
            // 只放一个 NaN/±inf，其它随机值；放少数块，检验 fallback 路径。
            a[13 * 32] = std::numeric_limits<float>::quiet_NaN();
            a[14 * 32 + 1] = std::numeric_limits<float>::infinity();
            a[15 * 32 + 2] = -std::numeric_limits<float>::infinity();
            b = a;
            ref_fp4(a.data(), static_cast<int32_t>(total), block, e8);
            dsv41::fp4_quant_dequant_inplace(b.data(),
                                             static_cast<int32_t>(total), block,
                                             e8);
            const int bad = cmp_bits(a, b);
            total_bad += bad;
            std::printf("e8m0=%d block=%d 512K+NaN/inf: bad=%d %s\n", e8 ? 1 : 0,
                        block, bad, bad == 0 ? "BIT-EXACT" : "MISMATCH");
        }
    }
    if (total_bad != 0) return 1;

    // ---- 3. 计时：32768 元素（两档 scale）----
    using Clock = std::chrono::steady_clock;
    for (bool e8 : {false, true}) {
        const int32_t n = 32768;
        std::vector<float> x0(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            x0[static_cast<size_t>(i)] =
                (static_cast<float>(rnd32() >> 8) / 16777216.0f - 0.5f) *
                ((rnd32() & 3) == 0 ? 8.0f : 2.0f);
        }
        std::vector<float> xr = x0, xv = x0;
        ref_fp4(xr.data(), n, 32, e8);
        dsv41::fp4_quant_dequant_inplace(xv.data(), n, 32, e8);
        const int bad = cmp_bits(xr, xv);
        std::vector<double> tr, tv;
        for (int r = 0; r < reps; ++r) {
            xr = x0;
            auto t0 = Clock::now();
            ref_fp4(xr.data(), n, 32, e8);
            tr.push_back(std::chrono::duration<double, std::micro>(
                             Clock::now() - t0)
                             .count());
            xv = x0;
            t0 = Clock::now();
            dsv41::fp4_quant_dequant_inplace(xv.data(), n, 32, e8);
            tv.push_back(std::chrono::duration<double, std::micro>(
                             Clock::now() - t0)
                             .count());
        }
        std::sort(tr.begin(), tr.end());
        std::sort(tv.begin(), tv.end());
        std::printf("fp4(32768) e8m0=%d bad=%d scalar_us=%.1f vec_us=%.1f "
                    "ratio=%.2fx\n",
                    e8 ? 1 : 0, bad, tr[tr.size() / 2], tv[tv.size() / 2],
                    tr[tr.size() / 2] / (tv[tv.size() / 2] + 1e-9));
    }
    return 0;
}
