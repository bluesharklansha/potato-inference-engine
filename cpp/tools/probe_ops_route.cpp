// probe_ops_route.cpp -- gate_inp 并行 route 的 BF16 单行点积逐位对拍 + 计时
//
// 被核对拍对象 = dsv41::matvec_quant(type 30, 串行 BF16 直通分支)。
// 探针里的 gate_dot_bf16 是 moe_forward.cpp gate_dot_bf16 的逐字复制
// （cvtepu16_epi32 + slli32(16) 在寄存器里转 f32；2 路累加器 / i+=16 /
//   acc0+acc1 -> lo+hi -> hadd -> hadd；标量尾巴 (u16<<16) 转 float）。
// 真正的「已编译进引擎的那份」由引擎首次调用时的 [ROUTE] 自检核对。
//
// 用法: ops_probe_route            (合成权重，纯 CPU，不需要模型/GPU)
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "linear.hpp"
#include "simd.hpp"   // 必须先于 __m256 代码包含：它定义 DSV41_HAVE_AVX2
#ifdef DSV41_HAVE_AVX2
#include <immintrin.h>
#endif

using namespace dsv41;

namespace {

inline float gate_dot_bf16(const uint16_t* DSV41_RESTRICT row,
                           const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#ifdef DSV41_HAVE_AVX2
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m256i h0 = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
            const __m256i h1 = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8)));
            const __m256 r0 = _mm256_castsi256_ps(_mm256_slli_epi32(h0, 16));
            const __m256 r1 = _mm256_castsi256_ps(_mm256_slli_epi32(h1, 16));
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
    for (; i < n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(row[i]) << 16;
        float r = 0.0f;
        std::memcpy(&r, &bits, sizeof(r));
        acc += r * x[i];
    }
    return acc;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint64_t g_rng = 0x243f6a8885a308d3ull;
uint64_t rnd64() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

void fill_bf16(std::vector<uint16_t>& w) {
    for (auto& v : w) {
        const uint64_t r = rnd64();
        const uint16_t sign = static_cast<uint16_t>((r >> 63) & 1u);
        const uint16_t exp = static_cast<uint16_t>(0x39 + ((r >> 40) % 0x0E));
        const uint16_t mant = static_cast<uint16_t>(r & 0x7F);
        v = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
    }
}

void fill_x(std::vector<float>& x) {
    std::mt19937_64 rng(0x9e3779b97f4a7c15ull);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
}

int32_t cmp_bits(const std::vector<float>& a, const std::vector<float>& b,
                 int64_t* maxulp) {
    int32_t bad = 0;
    int64_t mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua == ub) continue;
        ++bad;
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        const int64_t d =
            std::llabs(static_cast<int64_t>(ua) - static_cast<int64_t>(ub));
        if (d > mx) mx = d;
    }
    if (maxulp) *maxulp = mx;
    return bad;
}

/// 极小常驻池（与 moe_forward.cpp RoutePool 同形，够探针用）。
struct Pool {
    int nt = 0;
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, done;
    std::function<void(int)> job;
    uint64_t epoch = 0;
    int remaining = 0;
    bool quit = false;

    explicit Pool(int n) : nt(n) {
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([this, t] {
                // seen 必须是每线程局部：写成 Pool 成员会让先醒的 worker
                // 把 seen 改成新 epoch，其它 worker 的谓词立刻变假 -> 只剩
                // 一个 worker 干活，remaining 永远到不了 0（实测挂死）。
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> f;
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cv.wait(lk, [&] { return quit || epoch != seen; });
                        if (quit) return;
                        seen = epoch;
                        f = job;
                    }
                    f(t);
                    {
                        std::lock_guard<std::mutex> lk(m);
                        if (--remaining == 0) done.notify_one();
                    }
                }
            });
        }
    }
    void run(const std::function<void(int)>& f) {
        std::unique_lock<std::mutex> lk(m);
        job = f;
        remaining = nt;
        ++epoch;
        cv.notify_all();
        done.wait(lk, [&] { return remaining == 0; });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
};

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // ---- 1. 逐位对拍：并行 route 的行切分不改变每一行的算术 ----
    struct Shape { int32_t n_in, n_out; };
    const Shape shapes[] = {{16, 1},    {32, 3},    {100, 7}, {256, 9},
                            {5120, 33}, {5120, 384}};
    int64_t total_bad = 0;
    for (const Shape& s : shapes) {
        std::vector<uint16_t> w(static_cast<size_t>(s.n_in) * s.n_out);
        fill_bf16(w);
        std::vector<float> x(static_cast<size_t>(s.n_in));
        fill_x(x);
        QuantWeight qw;
        qw.type_id = 30;
        qw.data = reinterpret_cast<const uint8_t*>(w.data());
        qw.n_in = s.n_in;
        qw.n_out = s.n_out;
        std::vector<float> ref(s.n_out), par(s.n_out);
        std::vector<float> sc;
        if (!matvec_quant(qw, x.data(), ref.data(), &sc)) {
            std::printf("FATAL: matvec_quant failed\n");
            return 2;
        }
        const int nt = 16;
        const int32_t per = (s.n_out + nt - 1) / nt;
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([&, t] {
                const int32_t o0 = t * per;
                const int32_t o1 = std::min<int32_t>(s.n_out, o0 + per);
                for (int32_t o = o0; o < o1; ++o) {
                    par[o] = gate_dot_bf16(w.data() + (int64_t)o * s.n_in,
                                           x.data(), s.n_in);
                }
            });
        }
        for (auto& t : th) t.join();
        int64_t maxulp = 0;
        const int32_t bad = cmp_bits(ref, par, &maxulp);
        total_bad += bad;
        std::printf("[EXACT] %5d x %-4d  bad=%d max_ulp=%lld  %s\n", s.n_in,
                    s.n_out, bad, (long long)maxulp, bad == 0 ? "PASS" : "FAIL");
    }
    std::printf("精确对拍: %s (total_bad=%lld)\n",
                total_bad == 0 ? "ALL BIT-EXACT" : "MISMATCH",
                (long long)total_bad);
    if (total_bad != 0) return 1;

    // ---- 2. 计时：40 层 384x5120 BF16，串行 matvec_quant vs 16 线程并行 ----
    const int32_t NL = 40, NO = 384, NI = 5120;
    std::vector<std::vector<uint16_t>> W(NL);
    std::vector<std::vector<float>> XS(NL), Y(NL, std::vector<float>(NO));
    std::vector<QuantWeight> Q(NL);
    for (int l = 0; l < NL; ++l) {
        W[l].resize((size_t)NO * NI);
        fill_bf16(W[l]);
        XS[l].resize(NI);
        fill_x(XS[l]);
        Q[l].type_id = 30;
        Q[l].data = reinterpret_cast<const uint8_t*>(W[l].data());
        Q[l].n_in = NI;
        Q[l].n_out = NO;
    }
    std::vector<float> sc;
    for (int l = 0; l < NL; ++l) matvec_quant(Q[l], XS[l].data(), Y[l].data(), &sc);
    Pool pool(16);
    const int32_t per = (NO + 15) / 16;

    auto serial_40 = [&] {
        std::vector<float> y(NO);
        for (int l = 0; l < NL; ++l)
            matvec_quant(Q[l], XS[l].data(), y.data(), &sc);
    };
    auto parallel_40 = [&] {
        for (int l = 0; l < NL; ++l) {
            const uint16_t* b16 =
                reinterpret_cast<const uint16_t*>(Q[l].data);
            const float* x = XS[l].data();
            float* y = Y[l].data();
            pool.run([&](int t) {
                const int32_t o0 = t * per;
                const int32_t o1 = std::min<int32_t>(NO, o0 + per);
                const uint16_t* row = b16 + (int64_t)o0 * NI;
                for (int32_t o = o0; o < o1; ++o, row += NI)
                    y[o] = gate_dot_bf16(row, x, NI);
            });
        }
    };
    const int reps = 7;
    std::vector<double> ts, tp;
    for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        serial_40();
        double t1 = now_ms();
        parallel_40();
        double t2 = now_ms();
        parallel_40();
        double t3 = now_ms();
        serial_40();
        double t4 = now_ms();
        ts.push_back((t1 - t0) + (t4 - t3));
        tp.push_back((t2 - t1) + (t3 - t2));
    }
    std::sort(ts.begin(), ts.end());
    std::sort(tp.begin(), tp.end());
    std::printf("\n[TIME] 40 层 gate_inp(%dx%d BF16) 每 token:\n", NO, NI);
    std::printf("  serial matvec_quant : median %.2f ms [%.2f..%.2f]\n",
                ts[reps / 2], ts.front(), ts.back());
    std::printf("  parallel 16 threads : median %.2f ms [%.2f..%.2f]\n",
                tp[reps / 2], tp.front(), tp.back());
    std::printf("  speedup: %.2fx\n",
                ts[reps / 2] / std::max(1e-9, tp[reps / 2]));
    std::printf("  GB/s: serial %.1f -> parallel %.1f\n",
                NL * (double)NO * NI * 2 / (ts[reps / 2] * 1e6),
                NL * (double)NO * NI * 2 / (tp[reps / 2] * 1e6));
    return 0;
}
