// probe_ops_bf16.cpp -- BF16 matvec 直通（寄存器内 bf16->f32 后直接点积）逐位对拍 + 计时
//
// 参考实现 = 改动前 linear.cpp matvec_quant 的 BF16 分支逐字复制：
//   dequant_row(type 30) -> dequant_bf16 写入 scratch（(uint16<<16) 到 float）
//   -> 与 F32 分支同一段 AVX2 点积（2 路 FMA 累加器 + 8 步水平求和 + 标量尾巴）。
// 被测 = 现在的 matvec_quant（QuantWeight.type_id=30, gpu=nullptr）。
//
// 用法: ops_probe_bf16            (合成权重，纯 CPU，不需要模型/GPU)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dequant.hpp"
#include "linear.hpp"
#include "simd.hpp"   // 必须先于 __m256 代码包含：它定义 DSV41_HAVE_AVX2
#ifdef DSV41_HAVE_AVX2
#include <immintrin.h>
#endif

using namespace dsv41;

namespace {

// ---- 改动前的生产实现（逐字复制）----
void ref_matvec_bf16(const QuantWeight& w, const float* x, float* y,
                     std::vector<float>* scratch) {
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    scratch->resize(static_cast<size_t>(n_in));
    for (int64_t o = 0; o < w.n_out; ++o) {
        if (!dequant_by_type(30, w.data + o * (int64_t)n_in * 2,
                             scratch->data(), n_in)) {
            std::printf("FATAL: ref dequant failed\n");
            std::exit(2);
        }
        const float* row = scratch->data();
        float acc = 0.0f;
        int32_t i = 0;
#ifdef DSV41_HAVE_AVX2
        {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; i + 16 <= n_in; i += 16) {
                const __m256 r0 = _mm256_loadu_ps(row + i);
                const __m256 r1 = _mm256_loadu_ps(row + i + 8);
                const __m256 x0 = _mm256_loadu_ps(x + i);
                const __m256 x1 = _mm256_loadu_ps(x + i + 8);
                acc0 = _mm256_fmadd_ps(r0, x0, acc0);
                acc1 = _mm256_fmadd_ps(r1, x1, acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            __m128 lo = _mm256_castps256_ps128(acc0);
            __m128 hi = _mm256_extractf128_ps(acc0, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
        }
#endif
        for (; i < n_in; ++i) acc += row[i] * x[i];
        y[o] = acc;
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

using u16 = uint16_t;

// 随机 bf16 位型（含 0/-0/inf/NaN/非正规/正态）
void fill_bf16(std::vector<u16>& w, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const u16 specials[] = {0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7F81,
                            0x0001, 0x8001, 0x007F, 0x3F80, 0xBF80, 0x7F7F};
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t r = rng();
        if ((r & 0x3FF) == 0) {
            w[i] = specials[(r >> 10) % (sizeof(specials) / sizeof(specials[0]))];
        } else {
            // 正态分布的量级：指数 0x3C..0x43（~1e-2..1e2），随机符号+尾数
            const uint16_t sign = (r >> 63) & 1u;
            const uint16_t exp = static_cast<uint16_t>(0x3A + ((r >> 40) % 0x0C));
            const uint16_t mant = static_cast<uint16_t>(r & 0x7F);
            w[i] = static_cast<u16>((sign << 15) | (exp << 7) | mant);
        }
    }
}

void fill_x(std::vector<float>& x, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
}

// 逐位比较：返回 (不同个数, 最大 ulp 差)
void cmp_bits(const std::vector<float>& a, const std::vector<float>& b,
              int32_t* nbad, int64_t* maxulp) {
    int32_t bad = 0;
    int64_t mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua == ub) continue;
        ++bad;
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;  // NaN 位型不同不算
        const int64_t d = std::llabs(static_cast<int64_t>(ua) - static_cast<int64_t>(ub));
        if (d > mx) mx = d;
    }
    *nbad = bad;
    *maxulp = mx;
}

}  // namespace

int main() {
    // ---- 1. 逐位对拍：形状覆盖 step=16 对齐、余数尾巴、窄列 ----
    struct Shape { int32_t n_in, n_out; };
    const Shape shapes[] = {{16, 1},  {8, 3},   {24, 5},   {100, 7},
                            {256, 9}, {5120, 33}, {5120, 384}};
    int64_t total_bad = 0;
    int32_t tests = 0;
    for (const Shape& s : shapes) {
        std::vector<u16> w(static_cast<size_t>(s.n_in) * s.n_out);
        fill_bf16(w, 1234u + s.n_in * 17 + s.n_out);
        std::vector<float> x(s.n_in);
        fill_x(x, 99 + s.n_out);
        QuantWeight qw;
        qw.type_id = 30;
        qw.data = reinterpret_cast<const uint8_t*>(w.data());
        qw.n_in = s.n_in;
        qw.n_out = s.n_out;
        std::vector<float> yr(s.n_out), yn(s.n_out);
        std::vector<float> sc;
        ref_matvec_bf16(qw, x.data(), yr.data(), &sc);
        std::vector<float> sc2;
        const bool ok = matvec_quant(qw, x.data(), yn.data(), &sc2);
        if (!ok) {
            std::printf("FATAL: matvec_quant failed (%d x %d)\n", s.n_in, s.n_out);
            return 2;
        }
        int32_t nbad = 0;
        int64_t maxulp = 0;
        cmp_bits(yr, yn, &nbad, &maxulp);
        total_bad += nbad;
        ++tests;
        std::printf("[EXACT] %5d x %-4d  bad=%d max_ulp=%lld  %s\n", s.n_in,
                    s.n_out, nbad, (long long)maxulp, nbad == 0 ? "PASS" : "FAIL");
        if (nbad != 0) {
            // 诊断：第一处不一致的细节
            for (int32_t o = 0; o < s.n_out; ++o) {
                uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, &yr[o], 4);
                std::memcpy(&ub, &yn[o], 4);
                if (ua == ub) continue;
                std::printf("  o=%d ref=%08x(%g) new=%08x(%g)\n", o, ua, yr[o], ub,
                            yn[o]);
                std::printf("  w[0..7]:");
                for (int k = 0; k < std::min(8, s.n_in); ++k) std::printf(" %04x", w[o * s.n_in + k]);
                std::printf("\n  x[0..7]:");
                for (int k = 0; k < std::min(8, s.n_in); ++k) std::printf(" %.6g", x[k]);
                std::printf("\n");
                break;
            }
        }
    }
    // 全量 256^2 种 bf16 位型的转换一致性（单行 8 个权重拼成 64 行 x 16）
    {
        std::vector<u16> w(65536);
        for (int i = 0; i < 65536; ++i) w[i] = static_cast<u16>(i);
        const int32_t n_out = 4096, n_in = 16;
        QuantWeight qw;
        qw.type_id = 30;
        qw.data = reinterpret_cast<const uint8_t*>(w.data());
        qw.n_in = n_in;
        qw.n_out = n_out;
        // 用 1.0 的输入：输出就是每个 bf16 权重转成 f32 的值本身
        std::vector<float> yr(n_out), yn(n_out), one(n_in, 1.0f), sc;
        ref_matvec_bf16(qw, one.data(), yr.data(), &sc);
        matvec_quant(qw, one.data(), yn.data(), &sc);
        int32_t nbad = 0;
        int64_t maxulp = 0;
        cmp_bits(yr, yn, &nbad, &maxulp);
        total_bad += nbad;
        std::printf("[EXACT] 全部 65536 个 bf16 位型（x=1）bad=%d max_ulp=%lld %s\n",
                    nbad, (long long)maxulp, nbad == 0 ? "PASS" : "FAIL");
    }
    std::printf("精确对拍: %s (tests=%d total_bad=%lld)\n",
                total_bad == 0 ? "ALL BIT-EXACT" : "MISMATCH", tests,
                (long long)total_bad);
    if (total_bad != 0) return 1;

    // ---- 2. 计时：40 层 gate_inp 规模（384 x 5120 BF16），同进程 ABBA ----
    const int32_t NL = 40, NO = 384, NI = 5120;
    std::vector<std::vector<u16>> W(NL, std::vector<u16>((size_t)NO * NI));
    for (int l = 0; l < NL; ++l) {
        fill_bf16(W[l], 555 + (uint64_t)l);
        // 让每层权重落在不同的 cache 位置
    }
    std::vector<std::vector<float>> XS(NL);
    for (int l = 0; l < NL; ++l) {
        XS[l].resize(NI);
        fill_x(XS[l], 777 + (uint64_t)l);
    }
    std::vector<std::vector<float>> Y(NL, std::vector<float>(NO));
    std::vector<QuantWeight> Q(NL);
    for (int l = 0; l < NL; ++l) {
        Q[l].type_id = 30;
        Q[l].data = reinterpret_cast<const uint8_t*>(W[l].data());
        Q[l].n_in = NI;
        Q[l].n_out = NO;
    }
    // 预热一次（页/缓存）
    for (int l = 0; l < NL; ++l) {
        std::vector<float> sc;
        matvec_quant(Q[l], XS[l].data(), Y[l].data(), &sc);
    }
    const int reps = 7;
    std::vector<double> t_ref, t_new;
    std::vector<float> sc;
    for (int r = 0; r < reps; ++r) {
        // ABBA
        double t0 = now_ms();
        for (int l = 0; l < NL; ++l) {
            ref_matvec_bf16(Q[l], XS[l].data(), Y[l].data(), &sc);
        }
        double t1 = now_ms();
        for (int l = 0; l < NL; ++l) {
            matvec_quant(Q[l], XS[l].data(), Y[l].data(), &sc);
        }
        double t2 = now_ms();
        for (int l = 0; l < NL; ++l) {
            matvec_quant(Q[l], XS[l].data(), Y[l].data(), &sc);
        }
        double t3 = now_ms();
        for (int l = 0; l < NL; ++l) {
            ref_matvec_bf16(Q[l], XS[l].data(), Y[l].data(), &sc);
        }
        double t4 = now_ms();
        t_ref.push_back((t1 - t0) + (t4 - t3));
        t_new.push_back((t2 - t1) + (t3 - t2));
    }
    std::sort(t_ref.begin(), t_ref.end());
    std::sort(t_new.begin(), t_new.end());
    const double mr = t_ref[reps / 2], mn = t_new[reps / 2];
    std::printf("\n[TIME] 40 层 gate_inp(%dx%d BF16) 每 token:\n", NO, NI);
    std::printf("  old (dequant->scratch->dot) : median %.2f ms  [%.2f..%.2f]\n", mr,
                t_ref.front(), t_ref.back());
    std::printf("  new (register bf16->f32)   : median %.2f ms  [%.2f..%.2f]\n", mn,
                t_new.front(), t_new.back());
    std::printf("  speedup: %.2fx\n", mr / std::max(1e-9, mn));
    std::printf("  有效带宽(读 bf16 字节): old %.1f GB/s -> new %.1f GB/s\n",
                NL * (double)NO * NI * 2 / (mr * 1e6),
                NL * (double)NO * NI * 2 / (mn * 1e6));
    // 计时后再次逐位确认（防止计时循环内某次走岔）
    {
        std::vector<float> ya(NO), yb(NO);
        ref_matvec_bf16(Q[0], XS[0].data(), ya.data(), &sc);
        matvec_quant(Q[0], XS[0].data(), yb.data(), &sc);
        int32_t nb = 0;
        int64_t mu = 0;
        cmp_bits(ya, yb, &nb, &mu);
        std::printf("[POST] layer0 bad=%d\n", nb);
        if (nb != 0) return 1;
    }
    return 0;
}
