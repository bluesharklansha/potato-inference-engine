// ============================================================================
// diag_route.cpp —— MoE 路由逐段耗时拆解（纯 CPU，不需要模型文件）
//
// 目标：把 moe_forward_token 里的「路由」拆成若干可独立测量的段：
//   1. gate_inp 的 matvec（F32 5120x384，走 matvec_quant 的 CPU 路径）
//   2. 纯点积（不反量化，直接 F32 * F32），用来分离「反量化/分派」开销
//   3. sqrtsoftplus 激活（384 次）
//   4. noaux_tc 的 top-6 选择（partial_sort）
//   5. 完整 route_token()
//   6. 完整「gate matvec + route_token」= block_profile().moe_route_ms 的口径
//
// 权重用确定性伪随机数填充，不走 GGUF：路由这几段是纯计算，
// 与权重具体数值无关（只有分支预测可能受影响，此处数值分布做了对称化）。
//
// 用法：diag_route [迭代次数]
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <time.h>
#endif

#include "linear.hpp"
#include "moe.hpp"
#include "ops.hpp"
#include "simd.hpp"

using namespace dsv41;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

/// 从多轮测值里取统计量。
/// 本机（Xeon E5-2696 v3）同时跑着 VMware 虚拟机 / Resilio 同步 / 浏览器，
/// 偶发抢占会把个别轮次拉高 2-3 倍，所以单看平均会严重高估。
/// 这里报 min（最干净的一轮，最接近真实算力）与 p25（稳健下界）。
struct Stat {
    double min = 0;
    double p25 = 0;
    double median = 0;
};

Stat summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    Stat s;
    s.min = v.front();
    s.p25 = v[v.size() / 4];
    s.median = v[v.size() / 2];
    return s;
}

void report_stat(const char* name, const Stat& s) {
    std::printf("  %-30s min %7.4f  p25 %7.4f  med %7.4f ms\n", name, s.min,
                s.p25, s.median);
}

/// 每段测得的耗时同时给出「墙钟」与「线程 CPU 时间」。
///
/// 为什么要看线程时间：本机（Xeon E5-2696 v3，2.3 GHz 基频）上还有
/// VMware / Resilio / 浏览器在抢核，墙钟会被抢占拉高。
/// 线程时间只统计本线程真正跑过的周期，被换出时不涨，
/// 因此两者之差就是「被抢占/降频」的影响量。热量降频则会同时抬高两者，
/// 这时用 AVX2 基线的同轮测值做交叉校验。

/// 本线程累计 CPU 时间（ms）
///
/// 注意：必须用时间戳形式的 GetThreadTimes（FILETIME），不能依赖
/// 内核态的 GetProcessTimes 之外的自定义计时；这里 KERNEL+USER 相加
/// 才是真正的 CPU 时间。
static ULONGLONG ft_to_u64(const FILETIME& f) {
    ULARGE_INTEGER u;
    u.LowPart = f.dwLowDateTime;
    u.HighPart = f.dwHighDateTime;
    return u.QuadPart;
}

double thread_cpu_ms() {
#ifdef _WIN32
    FILETIME c, e, k, u;
    if (GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) {
        // FILETIME 单位 100ns；换成 ms
        return static_cast<double>(ft_to_u64(k) + ft_to_u64(u)) / 10000.0;
    }
    return 0.0;
#else
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 +
           static_cast<double>(ts.tv_nsec) / 1e6;
#endif
}

/// 跑 fn 迭代 n 次，返回 (墙钟 ms/次, 线程 CPU ms/次)
template <typename Fn>
void timed(const char* name, int n, Fn fn) {
    const double w0 = ms_since(Clock::now());
    const double c0 = thread_cpu_ms();
    for (int r = 0; r < n; ++r) fn(r);
    const double wall = (ms_since(Clock::now()) - w0) / n;
    const double cpu = (thread_cpu_ms() - c0) / n;
    std::printf("  %-34s %8.4f ms  (线程CPU %8.4f)\n", name, wall, cpu);
}

/// 把当前线程钉到一个核上，减少与其他进程的争抢抖动
void pin_to_core(int cpu) {
#ifdef _WIN32
    // 先放开到全部核，再收窄到单核，确保掩码在 >64 逻辑核时也有效
    const DWORD_PTR all = ~static_cast<DWORD_PTR>(0);
    SetThreadAffinityMask(GetCurrentThread(), all);
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(cpu / 64);
    ga.Mask = static_cast<KAFFINITY>(1ULL) << (cpu % 64);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) == 0) {
        std::printf("  [warn] SetThreadPriority 失败\n");
    }
#else
    (void)cpu;
#endif
}

/// 确定性伪随机（避免 <random> 在 MSVC 上的额外开销影响，也保证可复现）
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        // 映射到 [-0.5, 0.5)
        return static_cast<float>(static_cast<double>(s >> 11) *
                                  (1.0 / 9007199254740992.0)) -
               0.5f;
    }
};

/// 防止编译器把死代码消掉
volatile float g_sink = 0.0f;

void report(const char* name, double ms) {
    std::printf("  %-34s %8.4f ms\n", name, ms);
}

/// 标量 F32 点积（float 累加，模拟「教科书写法」）
float dot_scalar_f(const float* a, const float* b, int32_t n) {
    float s = 0.0f;
    for (int32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

#if defined(__AVX2__)
/// AVX2 F32 点积（8 路并行累加）
float dot_avx2(const float* a, const float* b, int32_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                               _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
#endif

/// 复刻 ops.cpp 里 dot() 的写法：double 累加，未向量化
/// （注意：这是 ops.cpp:145-149 的真实实现，matvec() 用它）
float dot_double_acc(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    // 本机满载的其他负载（VMware 虚拟机、Resilio 同步、浏览器）会把
    // 单线程测量抖动放大到 3 倍以上。钉核 + 提高线程优先级后，
    // 墙钟才可信。第二个参数可指定核号，默认 2。
    const int core = (argc > 2) ? std::atoi(argv[2]) : 2;
    pin_to_core(core);

    const int N = (argc > 1) ? std::atoi(argv[1]) : 0;   // 保留位，当前未用
    (void)N;

    constexpr int32_t kDim = 5120;
    constexpr int32_t kExperts = 384;
    constexpr int32_t kUsed = 6;

    std::printf("=== 环境 ===\n");
    std::printf("  AVX2 编译开关: %s\n", have_avx2() ? "ON" : "OFF");
    std::printf("  dim=%d  n_experts=%d  n_used=%d  绑核=%d\n", kDim, kExperts,
                kUsed, core);

    // ---- 构造数据 ----
    // gate_inp: (dim, n_experts) 的 F32 行主序矩阵，行 = 专家
    std::vector<float> W(static_cast<size_t>(kDim) * kExperts);
    Lcg rng(0x9E3779B97F4A7C15ULL);
    for (auto& v : W) v = rng.next() * 0.02f;   // 量级接近真实 gate 权重

    std::vector<float> x(static_cast<size_t>(kDim));
    for (auto& v : x) v = rng.next() * 4.0f;   // RMSNorm 输出量级

    std::vector<float> logits(static_cast<size_t>(kExperts), 0.0f);
    std::vector<float> bias(static_cast<size_t>(kExperts));
    for (auto& v : bias) v = rng.next() * 0.02f;

    std::vector<float> rowbuf(static_cast<size_t>(kDim), 0.0f);
    std::vector<float> scratch;

    // matvec_quant 用的 QuantWeight 视图（F32 = type 0）
    QuantWeight gw;
    gw.data = reinterpret_cast<const uint8_t*>(W.data());
    gw.type_id = 0;
    gw.n_in = kDim;
    gw.n_out = kExperts;

    std::printf("\n  gate_inp 矩阵: %d x %d F32 = %.2f MB, row_bytes=%lld\n",
                kDim, kExperts,
                static_cast<double>(W.size() * 4) / 1e6,
                (long long)gw.row_bytes());

    RouteConfig rc;
    rc.n_used = kUsed;
    rc.route_scale = 1.5f;
    rc.norm_topk = true;
    rc.gate_temp = 1.0f;

    // 每项报 min / p25 / median。min 是最干净的一轮，
    // 作为「这台机器在无干扰时能做到多快」的下界；
    // p25 作为稳健口径。两者差距大 = 被抢核，绝对值不可信。
    Stat st_scalar, st_double, st_avx2, st_mv, st_deq, st_route;

    // ---------------------------------------------------------------
    // 1. 纯点积基线：F32 x F32，不反量化、不分派
    // ---------------------------------------------------------------
    std::printf("\n=== 1. 纯点积基线（%d 行 x %d 维，F32，跳过反量化）===\n",
                kExperts, kDim);

    for (int r = 0; r < 30; ++r) {
        for (int32_t o = 0; o < kExperts; ++o)
            logits[static_cast<size_t>(o)] = dot_avx2(
                W.data() + static_cast<size_t>(o) * kDim, x.data(), kDim);
    }

    {
        std::vector<double> s, d, a;
        for (int r = 0; r < 60; ++r) {
            auto t0 = Clock::now();
            for (int32_t o = 0; o < kExperts; ++o)
                logits[static_cast<size_t>(o)] = dot_scalar_f(
                    W.data() + static_cast<size_t>(o) * kDim, x.data(), kDim);
            s.push_back(ms_since(t0)); g_sink += logits[0];

            t0 = Clock::now();
            for (int32_t o = 0; o < kExperts; ++o)
                logits[static_cast<size_t>(o)] = dot_double_acc(
                    W.data() + static_cast<size_t>(o) * kDim, x.data(), kDim);
            d.push_back(ms_since(t0)); g_sink += logits[0];

#if defined(__AVX2__)
            t0 = Clock::now();
            for (int32_t o = 0; o < kExperts; ++o)
                logits[static_cast<size_t>(o)] = dot_avx2(
                    W.data() + static_cast<size_t>(o) * kDim, x.data(), kDim);
            a.push_back(ms_since(t0)); g_sink += logits[0];
#endif
        }
        st_scalar = summarize(s);
        st_double = summarize(d);
#if defined(__AVX2__)
        st_avx2 = summarize(a);
#endif
    }

    report_stat("标量 float 累加", st_scalar);
    report_stat("double 累加（ops.cpp dot()）", st_double);
#if defined(__AVX2__)
    report_stat("AVX2 FMA", st_avx2);
#endif

    // ---------------------------------------------------------------
    // 2. matvec_quant 的 CPU 路径（含 dequant_row + 分派）
    // ---------------------------------------------------------------
    std::printf("\n=== 2. matvec_quant（生产路径，type=F32）===\n");
    {
        for (int r = 0; r < 20; ++r)
            matvec_quant(gw, x.data(), logits.data(), &scratch);

        std::vector<double> w_;
        for (int r = 0; r < 60; ++r) {
            auto t0 = Clock::now();
            if (!matvec_quant(gw, x.data(), logits.data(), &scratch)) {
                std::printf("  matvec_quant 失败\n");
                return 1;
            }
            w_.push_back(ms_since(t0));
            g_sink += logits[0];
        }
        st_mv = summarize(w_);
        report_stat("matvec_quant 总计", st_mv);
    }

    // 2b. 拆开：只做 dequant_row（F32 = memcpy 5120 float）* 384
    {
        std::vector<double> v;
        for (int r = 0; r < 60; ++r) {
            auto t0 = Clock::now();
            for (int32_t o = 0; o < kExperts; ++o) dequant_row(gw, o, rowbuf.data());
            v.push_back(ms_since(t0)); g_sink += rowbuf[0];
        }
        st_deq = summarize(v);
        report_stat("  其中 dequant_row x384", st_deq);
    }

    // 2c. route_token 内部的各段
    matvec_quant(gw, x.data(), logits.data(), &scratch);

    std::printf("\n=== 3. route_token 内部各段（单次，同一组 logits）===\n");

    // 3a. sqrtsoftplus x 384
    {
        std::vector<float> score(static_cast<size_t>(kExperts), 0.0f);
        const int M = 20000;
        auto t0 = Clock::now();
        for (int r = 0; r < M; ++r) {
            for (int32_t i = 0; i < kExperts; ++i)
                score[static_cast<size_t>(i)] =
                    sqrtsoftplus(logits[static_cast<size_t>(i)]);
            g_sink += score[static_cast<size_t>(r % kExperts)];
        }
        report("sqrtsoftplus x384", ms_since(t0) / M);
    }

    // 3b. bias 相加（select 分数）
    {
        std::vector<float> score(static_cast<size_t>(kExperts), 1.0f);
        std::vector<float> sel(static_cast<size_t>(kExperts), 0.0f);
        const int M = 20000;
        auto t0 = Clock::now();
        for (int r = 0; r < M; ++r) {
            for (int32_t i = 0; i < kExperts; ++i)
                sel[static_cast<size_t>(i)] =
                    score[static_cast<size_t>(i)] + bias[static_cast<size_t>(i)];
            g_sink += sel[static_cast<size_t>(r % kExperts)];
        }
        report("bias 相加 x384", ms_since(t0) / M);
    }

    // 3c. top-6：复刻 moe.cpp:46-55 的做法
    {
        std::vector<float> sel(static_cast<size_t>(kExperts), 0.0f);
        for (int32_t i = 0; i < kExperts; ++i)
            sel[static_cast<size_t>(i)] =
                logits[static_cast<size_t>(i)] + bias[static_cast<size_t>(i)];
        std::vector<int32_t> idx(static_cast<size_t>(kExperts));
        const int M = 20000;
        auto t0 = Clock::now();
        for (int r = 0; r < M; ++r) {
            std::iota(idx.begin(), idx.end(), int32_t{0});
            std::partial_sort(
                idx.begin(), idx.begin() + kUsed, idx.end(),
                [&](int32_t a, int32_t b) {
                    const float va = sel[static_cast<size_t>(a)];
                    const float vb = sel[static_cast<size_t>(b)];
                    if (va != vb) return va > vb;
                    return a < b;
                });
            g_sink += static_cast<float>(idx[0]);
        }
        report("top-6 partial_sort", ms_since(t0) / M);
    }

    // 3d. 对照：完整 sort
    {
        std::vector<float> sel(static_cast<size_t>(kExperts), 0.0f);
        for (int32_t i = 0; i < kExperts; ++i)
            sel[static_cast<size_t>(i)] =
                logits[static_cast<size_t>(i)] + bias[static_cast<size_t>(i)];
        std::vector<int32_t> idx(static_cast<size_t>(kExperts));
        const int M = 20000;
        auto t0 = Clock::now();
        for (int r = 0; r < M; ++r) {
            std::iota(idx.begin(), idx.end(), int32_t{0});
            std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
                const float va = sel[static_cast<size_t>(a)];
                const float vb = sel[static_cast<size_t>(b)];
                if (va != vb) return va > vb;
                return a < b;
            });
            g_sink += static_cast<float>(idx[0]);
        }
        report("(对照) 完整 std::sort", ms_since(t0) / M);
    }

    // ---------------------------------------------------------------
    // 4. 完整 route_token
    // ---------------------------------------------------------------
    std::printf("\n=== 4. route_token（完整，含 3 次 vector 分配）===\n");
    {
        RouteResult res;
        for (int r = 0; r < 50; ++r)
            res = route_token(logits.data(), kExperts, bias.data(), rc);

        std::vector<double> w_;
        for (int r = 0; r < 300; ++r) {
            auto t0 = Clock::now();
            res = route_token(logits.data(), kExperts, bias.data(), rc);
            w_.push_back(ms_since(t0));
            g_sink += res.weights[0];
        }
        st_route = summarize(w_);
        report_stat("route_token 总计", st_route);
    }

    // ---------------------------------------------------------------
    // 5. 生产口径：(gate matvec) + (route_token) = moe_route_ms
    // ---------------------------------------------------------------
    const double t_prod = st_mv.p25 + st_route.p25;
    std::printf("\n=== 5. 生产口径 moe_route_ms（moe_forward.cpp:222-249）===\n");
    std::printf("  %-30s p25 %7.4f  med %7.4f ms\n", "gate matvec", st_mv.p25,
                st_mv.median);
    std::printf("  %-30s p25 %7.4f  med %7.4f ms\n", "route_token",
                st_route.p25, st_route.median);
    std::printf("  %-30s p25 %7.4f  med %7.4f ms\n", "合计 / 层", t_prod,
                st_mv.median + st_route.median);
    std::printf("\n  外推 40 层 (按 p25): %.1f ms\n", t_prod * 40);
    std::printf("  外推 40 层 (按 med): %.1f ms\n",
                (st_mv.median + st_route.median) * 40);
    std::printf("  外推 40 层 (按 min): %.1f ms\n",
                (st_mv.min + st_route.min) * 40);
    std::printf("  报告值: 173 ms / 每层 4.3 ms\n");

    // ---------------------------------------------------------------
    // 6. 理论下限与差距
    // ---------------------------------------------------------------
    std::printf("\n=== 6. 理论下限与差距 ===\n");
    const double fma = static_cast<double>(kDim) * kExperts;
    const double peak_scalar = fma / 3.0e9 * 1000.0;
    const double peak_avx2 = fma / 8.0 / 3.0e9 * 1000.0;
    std::printf("  FMA 总数           %.0f (%.2f M)\n", fma, fma / 1e6);
    std::printf("  标量 @3GHz 理论    %.3f ms\n", peak_scalar);
    std::printf("  AVX2 @3GHz 理论    %.3f ms\n", peak_avx2);
    std::printf("  实测 标量   min    %.3f ms  -> %.0f%% 峰值\n", st_scalar.min,
                peak_scalar / st_scalar.min * 100.0);
    std::printf("  实测 double min    %.3f ms  -> %.0f%% 峰值\n", st_double.min,
                peak_scalar / st_double.min * 100.0);
#if defined(__AVX2__)
    std::printf("  实测 AVX2   min    %.3f ms  -> %.0f%% 峰值\n", st_avx2.min,
                peak_avx2 / st_avx2.min * 100.0);
    std::printf("\n  double 累加 / 标量 float 累加 = %.2fx\n",
                st_double.min / st_scalar.min);
    std::printf("  标量 float / AVX2              = %.2fx\n",
                st_scalar.min / st_avx2.min);
#endif
    std::printf("  matvec_quant / 纯 double 点积  = %.2fx（分派+反量化开销）\n",
                st_mv.min / st_double.min);

    // ---------------------------------------------------------------
    // 7. 若把 gate_inp 挂 GPU：每次调用的固定开销
    // ---------------------------------------------------------------
    std::printf("\n=== 7. gate_inp 走 GPU 的固定开销（估算，本工具不跑 CUDA）===\n");
    std::printf("  权重 5120x384 F32 = %.2f MB（可一次性常驻显存，不必每次传）\n",
                fma * 4 / 1e6);
    std::printf("  每次调用仍需: H2D x(5120 f=%.0f KB) + GEMV + D2H y(384 f=%.0f KB) + 同步\n",
                5120 * 4 / 1024.0, 384 * 4 / 1024.0);

    std::printf("\n(sink=%g)\n", static_cast<double>(g_sink));
    return 0;
}
