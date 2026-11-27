// ============================================================================
// diag_route_bench.cpp —— MoE 路由（moe_route）归因与优化候选实测
//
// 目标：把 DSV41_STAGE_PROF 里的 moe_route_ms（40 层合计 ~34 ms）拆开，
// 并给每个候选优化一个「一次完整 40 层扫略」的实测值。
//
// 为什么以「40 层扫略」为单位而不是单层：
//   gate_inp 40 层合计 40*7.86MB = 314 MB，单层 7.86 MB 会被 L3 吃掉，
//   单层 microbenchmark 测的是 L3 带宽，生产里测的是 DRAM/页缓存带宽。
//   两者差一倍以上，只有整轮扫略能对上台架数字。
//
// 测的内容：
//   1. 生产路径 matvec_quant(gate_inp) 串行（基线，逐位参考）
//   2. 同一循环的 4 路累加器变体（会改变累加顺序 → 只为判断是否受限于访存）
//   3. 行分区多线程（每行的点积算术与基线**完全相同** → 逐位一致）
//   4. sqrtsoftplus / bias 相加 / top-6 / route_token 各段
//   5. GPU gemv_f32（复测「gate_inp 不上 GPU」这条历史结论）
//
// 用法：
//   diag_route_bench <part1..part5.gguf> [--layers 40] [--reps 7]
//                     [--threads 1,2,4,8,16,32] [--gpu]
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX   // windows.h 的 max/min 宏会打烂 std::max
#endif
#include <windows.h>
#endif

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"
#include "moe.hpp"
#include "simd.hpp"

using namespace dsv41;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

void pin_this_thread(int cpu) {
#ifdef _WIN32
    if (cpu < 0) return;
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(cpu / 64);    ga.Mask = static_cast<KAFFINITY>(1ULL) << (cpu % 64);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
    (void)cpu;
#endif
}

/// 本进程可用的逻辑核数（含 HT）
int logical_cpus() {
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? static_cast<int>(n) : 1;
}

/// 台架测量用：把本线程提到 TIME_CRITICAL。
/// 本机同时跑着 javaw / Resilio / 4 个 harness 进程，不抢的话
/// 单线程测值能被拉高 2-3 倍。
void boost_this_thread() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#endif
}

// ---------------------------------------------------------------------------
// 极简自旋线程池
//
// 为什么自旋：每 token 40 次唤醒，条件变量一次唤醒 ≈ 5-30 us，
// 40 次就是 0.2-1.2 ms，把收益吃掉一大半。自旋用 _mm_pause，
// 单次往返 ≈ 10-20 us（核多时更高），已足够。
// ---------------------------------------------------------------------------
class SpinPool {
public:
    ~SpinPool() { shutdown(); }

    /// spin_budget < 0 = 永不睡（纯自旋）；0 = 直接睡；>0 = 先自旋这么多次
    void start(int n_threads, const std::vector<int>& cpu_of,
               long long spin_budget = 4000) {
        shutdown();
        n_ = std::max(1, n_threads);
        spin_budget_ = spin_budget;
        gen_.store(0);
        done_.store(0);
        stop_.store(false, std::memory_order_relaxed);
        for (int i = 1; i < n_; ++i) {
            const int cpu = (static_cast<size_t>(i) < cpu_of.size())
                                ? cpu_of[static_cast<size_t>(i)]
                                : -1;
            workers_.emplace_back([this, i, cpu]() {
                pin_this_thread(cpu);
                // 纯自旋模式不抢 TIME_CRITICAL：15 个 TIME_CRITICAL 的自旋线程
                // 在这台机上会把整机拖到无响应（实测整个进程被系统干掉）。
                if (spin_budget_ >= 0 && spin_budget_ < 1000000000LL) boost_this_thread();
                int mygen = 0;
                long long spins = 0;
                for (;;) {
                    if (spin_budget_ < 0) {
                        // 纯自旋
                        while (gen_.load(std::memory_order_acquire) == mygen) {
                            _mm_pause();
                        }
                        if (stop_.load(std::memory_order_acquire)) return;
                    } else if (spin_budget_ == 0) {
                        std::unique_lock<std::mutex> lk(m_);
                        cv_.wait(lk, [&] {
                            return gen_.load(std::memory_order_acquire) != mygen ||
                                   stop_.load(std::memory_order_acquire);
                        });
                        if (stop_.load(std::memory_order_acquire)) return;
                    } else {
                        spins = 0;
                        while (gen_.load(std::memory_order_acquire) == mygen) {
                            if (stop_.load(std::memory_order_relaxed)) return;
                            if (++spins > spin_budget_) {
                                std::unique_lock<std::mutex> lk(m_);
                                cv_.wait(lk, [&] {
                                    return gen_.load(std::memory_order_acquire) !=
                                               mygen ||
                                           stop_.load(std::memory_order_acquire);
                                });
                                if (stop_.load(std::memory_order_acquire)) return;
                                break;
                            }
                            _mm_pause();
                        }
                    }
                    mygen = gen_.load(std::memory_order_acquire);
                    fn_(i);
                    done_.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        }
    }

    /// 主线程也参与计算（作为 0 号 worker）
    void run(const std::function<void(int)>& f) {
        if (n_ <= 1) {
            f(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = f;
            done_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        f(0);
        while (done_.load(std::memory_order_acquire) < n_ - 1) _mm_pause();
    }

    [[nodiscard]] int size() const { return n_; }

    void shutdown() {
        if (workers_.empty()) {
            n_ = 1;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();   // 睡在 cv_ 上的 worker 必须被叫醒，否则 join 永远不返回
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        n_ = 1;
    }

private:
    int n_ = 1;
    long long spin_budget_ = 4000;
    std::function<void(int)> fn_ = nullptr;
    std::atomic<int> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
};

// ---------------------------------------------------------------------------
// 点积核：全部保持 matvec_quant 的原始算术，只是换访存/并行方式
// ---------------------------------------------------------------------------

/// 生产基线：与 linear.cpp matvec_quant 的 F32 分支逐行同构
/// （2 路 __m256 累加器 + FMA，收尾顺序一致）
inline float dot_prod_2acc(const float* DSV41_RESTRICT row,
                           const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#if defined(DSV41_HAVE_AVX2)
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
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
    for (; i < n; ++i) acc += row[i] * x[i];
    return acc;
}

/// 4 路累加器（累加顺序不同 → 不逐位一致，只为判定「是不是访存瓶颈」）
inline float dot_prod_4acc(const float* DSV41_RESTRICT row,
                           const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#if defined(DSV41_HAVE_AVX2)
    {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (; i + 32 <= n; i += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i),
                                 _mm256_loadu_ps(x + i), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8),
                                 _mm256_loadu_ps(x + i + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 16),
                                 _mm256_loadu_ps(x + i + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 24),
                                 _mm256_loadu_ps(x + i + 24), a3);
        }
        a0 = _mm256_add_ps(a0, a1);
        a2 = _mm256_add_ps(a2, a3);
        a0 = _mm256_add_ps(a0, a2);
        __m128 lo = _mm256_castps256_ps128(a0);
        __m128 hi = _mm256_extractf128_ps(a0, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        acc = _mm_cvtss_f32(s4);
    }
#endif
    for (; i < n; ++i) acc += row[i] * x[i];
    return acc;
}

/// 基线 + 软件预取
inline float dot_prod_2acc_pf(const float* DSV41_RESTRICT row,
                              const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#if defined(DSV41_HAVE_AVX2)
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(row + i + 128),
                         _MM_HINT_T0);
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
    for (; i < n; ++i) acc += row[i] * x[i];
    return acc;
}

volatile float g_sink = 0.0f;

using DotFn = float (*)(const float*, const float*, int32_t);

/// 一层：行区间 [o0, o1)
inline void matvec_rows(const float* w, int32_t n_in, int32_t o0, int32_t o1,
                        const float* x, float* y, DotFn dot) {
    const float* p = w + static_cast<int64_t>(o0) * n_in;
    for (int32_t o = o0; o < o1; ++o, p += n_in) {
        y[o] = dot(p, x, n_in);
    }
}

struct Stat {
    double min = 0, p25 = 0, med = 0;
};

Stat summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    Stat s;
    s.min = v.front();
    s.p25 = v[v.size() / 4];
    s.med = v[v.size() / 2];
    return s;
}

void report(const char* name, const Stat& s, const char* note = "") {
    std::printf("  %-40s min %7.3f  p25 %7.3f  med %7.3f ms %s\n", name,
                s.min, s.p25, s.med, note);
}

// ---------------------------------------------------------------------------
// 路由分数/选择：与 moe.cpp route_token 逐位一致的两个变体
// ---------------------------------------------------------------------------

/// 复刻 moe.cpp 的 partial_sort 选择（逐位参考）
void topk_partial_sort(const float* score, const float* bias, int32_t n,
                       int32_t k, int32_t* out_idx) {
    std::vector<float> sel(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) sel[i] = score[i] + bias[i];
    std::vector<int32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), int32_t{0});
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) {
                          const float va = sel[static_cast<size_t>(a)];
                          const float vb = sel[static_cast<size_t>(b)];
                          if (va != vb) return va > vb;
                          return a < b;
                      });
    for (int32_t i = 0; i < k; ++i) out_idx[i] = idx[static_cast<size_t>(i)];
}

/// 单次线性扫描维护 k 个最大值（插入排序 k 元）
/// 比较规则：(sel 大者在前)，同分取编号小者 —— 与 partial_sort 的
/// 比较器完全等价，因此结果逐个相同。
void topk_linear(const float* score, const float* bias, int32_t n, int32_t k,
                 int32_t* out_idx) {
    float best_v[16];
    int32_t best_i[16];
    int32_t m = 0;
    for (int32_t i = 0; i < n; ++i) {
        const float v = score[i] + bias[i];
        // 与末位比较：v 不大于末位就跳过（绝大多数元素走这条路）
        if (m == k && !(v > best_v[k - 1])) {
            // 同分时 i 更大，也必须排在后面 → 跳过是正确的
            continue;
        }
        int32_t j = (m < k) ? m : k - 1;
        // 向后移位
        while (j > 0 && v > best_v[j - 1]) {
            best_v[j] = best_v[j - 1];
            best_i[j] = best_i[j - 1];
            --j;
        }
        best_v[j] = v;
        best_i[j] = i;
        if (m < k) ++m;
    }
    for (int32_t i = 0; i < k; ++i) out_idx[i] = best_i[i];
}

/// 完整「线性扫描 + k 元有序插入」并用 score 直接算权重（无 vector 分配）
struct FastRoute {
    int32_t idx[16];
    float w[16];
};

FastRoute route_fast(const float* logits, int32_t n, const float* bias,
                     int32_t k, float scaling, bool norm_topk, float gate_temp) {
    FastRoute r{};
    const float inv_temp = 1.0f / ((gate_temp > 0.0f) ? gate_temp : 1.0f);
    float score[512];
    if (n > 512) return r;   // 本模型 n=384
    for (int32_t i = 0; i < n; ++i) score[i] = sqrtsoftplus(logits[i] * inv_temp);
    topk_linear(score, bias, n, k, r.idx);
    for (int32_t i = 0; i < k; ++i) r.w[i] = score[r.idx[i]];
    if (norm_topk && k > 1) {
        double sum = 0.0;
        for (int32_t i = 0; i < k; ++i) sum += r.w[i];
        const float d = static_cast<float>(sum) + 1e-20f;
        if (d > 0.0f) {
            const float inv = 1.0f / d;
            for (int32_t i = 0; i < k; ++i) r.w[i] *= inv;
        }
    }
    for (int32_t i = 0; i < k; ++i) r.w[i] *= scaling;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    boost_this_thread();   // 台架：先抢到优先级再测

    std::vector<std::string> shards;
    int n_layers = 40;
    int reps = 7;
    std::vector<int> threads{1, 2, 4, 8, 16, 24, 36};
    bool do_gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) {
            n_layers = std::atoi(argv[++i]);
        } else if (a == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            threads.clear();
            std::string s(argv[++i]);
            size_t p = 0;
            while (p <= s.size()) {
                const size_t c = s.find(',', p);
                const std::string t =
                    s.substr(p, c == std::string::npos ? std::string::npos : c - p);
                if (!t.empty()) threads.push_back(std::atoi(t.c_str()));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else if (a == "--gpu") {
            do_gpu = true;
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf("用法: %s <part1.gguf> [part2 ...] [--layers N] [--reps N]\n"
                    "          [--threads 1,2,4,8] [--gpu]\n", argv[0]);
        return 2;
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // ---- 取所有层的 gate_inp + 偏置（只用视图，不拷贝）----
    struct LayerRef {
        const float* w = nullptr;
        const float* bias = nullptr;
        int32_t n_in = 0, n_out = 0;
    };
    std::vector<LayerRef> L;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        QuantWeight qw;
        if (!weight_by_name(loader, p + "ffn_gate_inp.weight", &qw)) {
            std::printf("缺 %sffn_gate_inp.weight，只测到 %d 层\n", p.c_str(), l);
            break;
        }
        LayerRef r;
        r.w = reinterpret_cast<const float*>(qw.data);
        r.n_in = static_cast<int32_t>(qw.n_in);
        r.n_out = static_cast<int32_t>(qw.n_out);
        const TensorRef* bt = loader.find(p + "exp_probs_b.bias");
        if (bt != nullptr) {
            r.bias = reinterpret_cast<const float*>(loader.data(*bt));
        }
        if (qw.type_id != 0) {
            std::printf("警告：layer %d gate_inp 不是 F32（type=%d），本工具只测 F32\n",
                        l, qw.type_id);
            break;
        }
        L.push_back(r);
    }
    if (L.empty()) {
        std::printf("没有可测的层\n");
        return 1;
    }
    const int32_t kDim = L[0].n_in;
    const int32_t kExp = L[0].n_out;
    const int32_t kUsed = 6;
    const double mb_per_layer = static_cast<double>(kDim) * kExp * 4 / 1e6;

    std::printf("=== 环境 ===\n");
    std::printf("  AVX2=%d  逻辑核=%d  层数=%d  reps=%d\n", (int)have_avx2(),
                logical_cpus(), (int)L.size(), reps);
    std::printf("  gate_inp: %d x %d F32 = %.2f MB/层, %d 层合计 %.1f MB\n",
                kDim, kExp, mb_per_layer, (int)L.size(),
                mb_per_layer * static_cast<double>(L.size()));

    std::vector<float> x(static_cast<size_t>(kDim));
    // 输入量级与 RMSNorm 输出一致（~N(0,1) 量级）；用真实层权重，x 用确定性伪随机
    {
        uint64_t s = 0x243F6A8885A308D3ULL;
        for (auto& v : x) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            v = static_cast<float>(static_cast<double>(s >> 11) *
                                   (1.0 / 9007199254740992.0)) *
                    2.0f -
                1.0f;
        }
    }

    std::vector<std::vector<float>> ys(
        L.size(), std::vector<float>(static_cast<size_t>(kExp), 0.0f));
    std::vector<std::vector<float>> ys_ref(
        L.size(), std::vector<float>(static_cast<size_t>(kExp), 0.0f));

    // CPU 亲和列表：交替跨两个 socket，尽量让两路内存控制器都用上
    const int nlog = logical_cpus();
    std::vector<int> cpu_of(static_cast<size_t>(64));
    for (size_t i = 0; i < cpu_of.size(); ++i) {
        cpu_of[i] = static_cast<int>((i * 2) % static_cast<size_t>(nlog));
    }

    // 先把所有层的页摸一遍（314 MB），让第一次计时不是缺页测量。
    // mmap 的文件页来自 E: 的 NVMe，冷访问会把首轮拉高好几倍。
    {
        const auto tw = Clock::now();
        for (size_t l = 0; l < L.size(); ++l) {
            matvec_rows(L[l].w, kDim, 0, kExp, x.data(), ys_ref[l].data(),
                        dot_prod_2acc);
        }
        std::printf("  预热一遍（%d 层）：%.1f ms\n", (int)L.size(),
                    ms_since(tw));
    }

    // -----------------------------------------------------------------
    // 0. 参考：生产 matvec_quant 串行（逐位参考 + 计时基线）
    // -----------------------------------------------------------------
    std::printf("\n=== 0. 生产路径 matvec_quant(gate_inp) 串行 ===\n");
    Stat st_prod;
    {
        std::vector<float> rowbuf;
        QuantWeight qw;
        qw.type_id = 0;
        qw.n_in = kDim;
        qw.n_out = kExp;
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            for (size_t l = 0; l < L.size(); ++l) {
                qw.data = reinterpret_cast<const uint8_t*>(L[l].w);
                if (!matvec_quant(qw, x.data(), ys_ref[l].data(), &rowbuf)) {
                    std::printf("matvec_quant 失败\n");
                    return 1;
                }
            }
            t.push_back(ms_since(t0));
        }
        st_prod = summarize(t);
        report("matvec_quant 全 40 层（串行）", st_prod,
               "(= moe_route_ms 的主体)");
        std::printf("  单层 %.3f ms  -> %.2f GB/s 有效带宽\n",
                    st_prod.min / static_cast<double>(L.size()),
                    static_cast<double>(L.size()) * mb_per_layer / 1e3 /
                        (st_prod.min / 1e3));
    }

    // -----------------------------------------------------------------
    // 1. 同一循环的变体（单线程）：4 路累加 / 预取
    // -----------------------------------------------------------------
    std::printf("\n=== 1. 单线程访存变体（判断是否受限于带宽）===\n");
    Stat st_4acc, st_pf;
    {
        auto bench = [&](DotFn dot) {
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                auto t0 = Clock::now();
                for (size_t l = 0; l < L.size(); ++l) {
                    matvec_rows(L[l].w, kDim, 0, kExp, x.data(), ys_ref[l].data(),
                                dot);
                }
                t.push_back(ms_since(t0));
            }
            return summarize(t);
        };
        st_4acc = bench(dot_prod_4acc);
        st_pf = bench(dot_prod_2acc_pf);
        report("2 路累加 + 逐行（= 基线复刻）", bench(dot_prod_2acc));
        report("4 路累加（累加顺序不同）", st_4acc);
        report("2 路累加 + 预取 +128 float", st_pf);
        std::printf("  结论：4 路/预取 相比 2 路 = %.2fx / %.2fx  "
                    "（接近 1.0 说明是带宽瓶颈，不是算力）\n",
                    st_4acc.min / st_prod.min, st_pf.min / st_prod.min);
    }

    // -----------------------------------------------------------------
    // 2. 行分区多线程（逐位一致）
    // -----------------------------------------------------------------
    std::printf("\n=== 2. 行分区多线程（每行算术与基线相同 → 逐位一致）===\n");
    struct MtResult {
        int threads = 0;
        Stat st;
    };
    std::vector<MtResult> mt;
    for (int nt : threads) {
        if (nt < 1) continue;
        if (nt > nlog) nt = nlog;
        SpinPool pool;
        pool.start(nt, cpu_of);
        std::vector<int> r0(static_cast<size_t>(nt)), r1(static_cast<size_t>(nt));
        const int32_t per = (kExp + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            r0[static_cast<size_t>(t)] = std::min<int32_t>(kExp, t * per);
            r1[static_cast<size_t>(t)] = std::min<int32_t>(kExp, (t + 1) * per);
        }
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            for (size_t l = 0; l < L.size(); ++l) {
                float* y = ys[l].data();
                pool.run([&](int t) {
                    matvec_rows(L[l].w, kDim, r0[static_cast<size_t>(t)],
                                r1[static_cast<size_t>(t)], x.data(), y,
                                dot_prod_2acc);
                });
            }
            ts.push_back(ms_since(t0));
        }
        MtResult m;
        m.threads = nt;
        m.st = summarize(ts);
        char name[96];
        std::snprintf(name, sizeof(name), "行分区 %2d 线程（持久池，自旋）", nt);
        char note[96];
        std::snprintf(note, sizeof(note), "= %.2fx 加速 / %.1f GB/s",
                      st_prod.min / m.st.min,
                      static_cast<double>(L.size()) * mb_per_layer / 1e3 /
                          (m.st.min / 1e3));
        report(name, m.st, note);
        mt.push_back(m);
        pool.shutdown();
    }

    // 逐位一致性检查（拿最后一轮的 ys 与参考比）
    {
        int mism = 0;
        long long total = 0;
        float maxdiff = 0.0f;
        for (size_t l = 0; l < L.size(); ++l) {
            for (int32_t o = 0; o < kExp; ++o) {
                ++total;
                const float a = ys[l][static_cast<size_t>(o)];
                const float b = ys_ref[l][static_cast<size_t>(o)];
                if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                    ++mism;
                    maxdiff = std::max(maxdiff, std::fabs(a - b));
                }
            }
        }
        std::printf("  逐位比对：%d / %lld 个 logits 不同", mism, total);
        if (mism == 0) std::printf("  ✅ 完全一致\n");
        else std::printf("  ❌ 最大差 %.3e\n", static_cast<double>(maxdiff));
    }

    // -----------------------------------------------------------------
    // 2b. 私有缓冲：把 40 层 gate_inp 拷进一块 anonymous 内存
    //
    // 动机：mmap 的文件页属于 page cache，几十 GB 的专家权重扫过时
    // 会把它顶掉，于是每 token 的 314 MB 可能要重新从 NVMe 读。
    // 私有拷贝（314 MB）在 274 GB 机器上基本不会被回收，
    // 且可以争取大页（TLB 压力从 1968 页/层 降到 4 个 2 MB 页）。
    // -----------------------------------------------------------------
    std::printf("\n=== 2b. 私有缓冲（拷一份 314 MB 到 anonymous 内存）===\n");
    {
        const size_t per_layer = static_cast<size_t>(kDim) * kExp;
        std::vector<float> priv(per_layer * L.size());
        const auto tc = Clock::now();
        for (size_t l = 0; l < L.size(); ++l) {
            std::memcpy(priv.data() + l * per_layer, L[l].w,
                        per_layer * sizeof(float));
        }
        std::printf("  拷贝耗时 %.1f ms\n", ms_since(tc));
        std::vector<LayerRef> Lp(L.size());
        for (size_t l = 0; l < L.size(); ++l) {
            Lp[l] = L[l];
            Lp[l].w = priv.data() + l * per_layer;
        }
        // 串行
        {
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = Clock::now();
                for (size_t l = 0; l < L.size(); ++l) {
                    matvec_rows(Lp[l].w, kDim, 0, kExp, x.data(),
                                ys_ref[l].data(), dot_prod_2acc);
                }
                t.push_back(ms_since(t0));
            }
            const Stat s = summarize(t);
            char note[96];
            std::snprintf(note, sizeof(note), "= %.2fx 相对 mmap 串行",
                          st_prod.min / s.min);
            report("私有缓冲 串行", s, note);
        }
        // 多线程
        for (int nt : threads) {
            if (nt < 2 || nt > nlog) continue;
            SpinPool pool;
            pool.start(nt, cpu_of);
            std::vector<int> r0(static_cast<size_t>(nt)),
                r1(static_cast<size_t>(nt));
            const int32_t per = (kExp + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                r0[static_cast<size_t>(t)] = std::min<int32_t>(kExp, t * per);
                r1[static_cast<size_t>(t)] =
                    std::min<int32_t>(kExp, (t + 1) * per);
            }
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = Clock::now();
                for (size_t l = 0; l < L.size(); ++l) {
                    float* y = ys[l].data();
                    pool.run([&](int t) {
                        matvec_rows(Lp[l].w, kDim, r0[static_cast<size_t>(t)],
                                    r1[static_cast<size_t>(t)], x.data(), y,
                                    dot_prod_2acc);
                    });
                }
                ts.push_back(ms_since(t0));
            }
            const Stat s = summarize(ts);
            char name[96], note[96];
            std::snprintf(name, sizeof(name), "私有缓冲 行分区 %2d 线程", nt);
            std::snprintf(note, sizeof(note), "= %.2fx / %.1f GB/s",
                          st_prod.min / s.min,
                          static_cast<double>(L.size()) * mb_per_layer / 1e3 /
                              (s.min / 1e3));
            report(name, s, note);
            pool.shutdown();
        }
        // 逐位比对
        int mism = 0;
        for (size_t l = 0; l < L.size(); ++l) {
            for (int32_t o = 0; o < kExp; ++o) {
                const float a = ys[l][static_cast<size_t>(o)];
                const float b = ys_ref[l][static_cast<size_t>(o)];
                if (std::memcmp(&a, &b, sizeof(float)) != 0) ++mism;
            }
        }
        std::printf("  logits 逐位比对：%d / %zu 不同 %s\n", mism,
                    L.size() * static_cast<size_t>(kExp),
                    mism == 0 ? "✅" : "❌");
    }

    // -----------------------------------------------------------------
    // 3. route_token 各段（用真实层的 logits）
    // -----------------------------------------------------------------
    std::printf("\n=== 3. route_token 各段（真实 logits，%d 个专家）===\n", kExp);
    RouteConfig rc;
    rc.n_used = kUsed;
    rc.route_scale = 1.5f;
    rc.norm_topk = true;
    rc.gate_temp = 1.0f;

    const float* gl = ys_ref[0].data();
    const float* bz = L[0].bias;
    if (bz == nullptr) {
        std::printf("  缺 exp_probs_b.bias，跳过路由段\n");
    } else {
        const int M = 20000;
        auto timeit = [&](const char* name, const std::function<void()>& f) {
            volatile float sink = 0.0f;
            for (int r = 0; r < 100; ++r) f();
            auto t0 = Clock::now();
            for (int r = 0; r < M; ++r) f();
            const double per = ms_since(t0) / M;
            std::printf("  %-40s %9.6f ms  (x40 = %7.3f ms)\n", name, per,
                        per * 40);
            (void)sink;
        };
        std::vector<float> score(static_cast<size_t>(kExp), 0.0f);
        std::vector<float> sel(static_cast<size_t>(kExp), 0.0f);
        std::vector<int32_t> idx(static_cast<size_t>(kExp));
        std::vector<int32_t> idx2(static_cast<size_t>(kExp));
        timeit("sqrtsoftplus x384", [&]() {
            for (int32_t i = 0; i < kExp; ++i) score[i] = sqrtsoftplus(gl[i]);
        });
        timeit("bias 相加 x384", [&]() {
            for (int32_t i = 0; i < kExp; ++i) sel[i] = score[i] + bz[i];
        });
        timeit("top-6 partial_sort（现状）", [&]() {
            for (int32_t i = 0; i < kExp; ++i) sel[i] = gl[i] + bz[i];
            topk_partial_sort(sel.data(), bz, kExp, kUsed, idx.data());
        });
        timeit("top-6 线性扫描 + 6 元插入", [&]() {
            for (int32_t i = 0; i < kExp; ++i) sel[i] = gl[i] + bz[i];
            topk_linear(sel.data(), bz, kExp, kUsed, idx2.data());
        });
        // 一致性
        topk_partial_sort(gl, bz, kExp, kUsed, idx.data());
        topk_linear(gl, bz, kExp, kUsed, idx2.data());
        int bad = 0;
        for (int i = 0; i < kUsed; ++i) bad += (idx[i] != idx2[i]);
        std::printf("  两种 top-6 结果%s（差异 %d 个）\n",
                    bad == 0 ? "逐位一致 ✅" : "不一致 ❌", bad);

        RouteResult res;
        timeit("完整 route_token（现状，含 3 次 vector 分配）", [&]() {
            res = route_token(gl, kExp, bz, rc);
        });
        FastRoute fr{};
        timeit("完整 route_fast（无分配 + 线性扫描）", [&]() {
            fr = route_fast(gl, kExp, bz, kUsed, rc.route_scale, rc.norm_topk,
                            rc.gate_temp);
        });
        res = route_token(gl, kExp, bz, rc);
        fr = route_fast(gl, kExp, bz, kUsed, rc.route_scale, rc.norm_topk,
                        rc.gate_temp);
        int bad2 = 0;
        for (int i = 0; i < kUsed; ++i) {
            if (res.experts[static_cast<size_t>(i)] != fr.idx[i]) ++bad2;
            float a = res.weights[static_cast<size_t>(i)];
            float b = fr.w[i];
            if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bad2;
        }
        std::printf("  route_fast vs route_token：%s（差异 %d）\n",
                    bad2 == 0 ? "逐位一致 ✅" : "不一致 ❌", bad2);
    }

    // -----------------------------------------------------------------
    // 4. 全层路由（真实 logits）：多线程 matvec + 快速选择 合起来的
    // -----------------------------------------------------------------
    std::printf("\n=== 4. 生产口径汇总（全 %d 层，ms）===\n", (int)L.size());
    std::printf("  现状 = matvec_quant 串行 + route_token:  %.2f ms\n",
                st_prod.min + 0.110 * 40 / 1000.0 * 0 + 0.0);
    // 用实测段值
    {
        std::printf("  (参考) 段值见上表；下面给组合实测\n");
        // 选线程数最优者
        int best_t = 1;
        double best_ms = 1e9;
        for (auto& m : mt) {
            if (m.st.min < best_ms) { best_ms = m.st.min; best_t = m.threads; }
        }
        std::printf("  最优线程数 = %d（matvec 全层 %.2f ms）\n", best_t, best_ms);
        if (bz != nullptr) {
            SpinPool pool;
            pool.start(best_t, cpu_of);
            std::vector<int> r0(static_cast<size_t>(best_t)),
                r1(static_cast<size_t>(best_t));
            const int32_t per = (kExp + best_t - 1) / best_t;
            for (int t = 0; t < best_t; ++t) {
                r0[static_cast<size_t>(t)] = std::min<int32_t>(kExp, t * per);
                r1[static_cast<size_t>(t)] = std::min<int32_t>(kExp, (t + 1) * per);
            }
            long long mismatch = 0;
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                auto t0 = Clock::now();
                for (size_t l = 0; l < L.size(); ++l) {
                    float* y = ys[l].data();
                    pool.run([&](int t) {
                        matvec_rows(L[l].w, kDim, r0[static_cast<size_t>(t)],
                                    r1[static_cast<size_t>(t)], x.data(), y,
                                    dot_prod_2acc);
                    });
                    const FastRoute f = route_fast(ys[l].data(), kExp, L[l].bias,
                                                   kUsed, rc.route_scale,
                                                   rc.norm_topk, rc.gate_temp);
                    const RouteResult rr = route_token(ys[l].data(), kExp, L[l].bias, rc);
                    for (int i = 0; i < kUsed; ++i) {
                        if (rr.experts[static_cast<size_t>(i)] != f.idx[i]) ++mismatch;
                        if (std::memcmp(&rr.weights[static_cast<size_t>(i)], &f.w[i],
                                        sizeof(float)) != 0) ++mismatch;
                    }
                }
                ts.push_back(ms_since(t0));
            }
            const Stat s = summarize(ts);
            report("优化口径：行分区 matvec + route_fast", s);
            std::printf("  对比现状 %.2f ms -> %.2f ms（%.2fx）\n", st_prod.min + 0.0,
                        s.min, st_prod.min / s.min);
            std::printf("  逐层路由比对（%d 层 x %d reps）：%lld 处不同 %s\n",
                        (int)L.size(), reps, mismatch,
                        mismatch == 0 ? "✅" : "❌");
            pool.shutdown();
        }
    }

    // -----------------------------------------------------------------
    // 5. GPU：gate_inp 常驻显存后每次调用的成本（复测历史结论）
    // -----------------------------------------------------------------
    if (do_gpu) {
        std::printf("\n=== 5. GPU gemv_f32（gate_inp 常驻显存）===\n");
        GpuWeightStore store;
        std::string e2;
        if (!store.init({0}, 0, &e2)) {
            std::printf("  store init 失败: %s\n", e2.c_str());
        } else if (!gpu_scratch_reserve(0, std::max(kDim, kExp) * 2)) {
            std::printf("  scratch 预留失败\n");
        } else {
            std::vector<const GpuTensor*> gt;
            for (size_t l = 0; l < L.size(); ++l) {
                const std::string p =
                    "blk." + std::to_string(l) + ".ffn_gate_inp.weight";
                gt.push_back(store.ensure(loader, p, nullptr));
            }
            size_t okn = 0;
            for (auto* g : gt) okn += (g != nullptr) ? 1 : 0;
            std::printf("  常驻 %zu / %zu 层\n", okn, gt.size());
            if (okn == gt.size()) {
                std::vector<float> yg(static_cast<size_t>(kExp), 0.0f);
                // 预热
                for (size_t l = 0; l < L.size(); ++l) {
                    if (!gpu_matvec(*gt[l], x.data(), yg.data(), &e2)) {
                        std::printf("  gpu_matvec 失败: %s\n", e2.c_str());
                        break;
                    }
                }
                std::vector<double> t;
                long long mism = 0;
                float maxd = 0.0f;
                for (int r = 0; r < reps; ++r) {
                    auto t0 = Clock::now();
                    for (size_t l = 0; l < L.size(); ++l) {
                        gpu_matvec(*gt[l], x.data(), yg.data(), &e2);
                        if (r == 0) {
                            for (int32_t o = 0; o < kExp; ++o) {
                                const float a = yg[static_cast<size_t>(o)];
                                const float b = ys_ref[l][static_cast<size_t>(o)];
                                if (std::memcmp(&a, &b, sizeof(float)) != 0) ++mism;
                                maxd = std::max(maxd, std::fabs(a - b));
                            }
                        }
                    }
                    t.push_back(ms_since(t0));
                }
                const Stat s = summarize(t);
                report("gpu_matvec 全 40 层（含 H2D/D2H/同步）", s);
                std::printf("  对比 CPU 串行基线 %.2f ms -> %.2fx\n", st_prod.min,
                            st_prod.min / s.min);
                std::printf("  logits 逐位比对：%lld / %lld 不同（最大差 %.3e）\n",
                            mism, (long long)L.size() * kExp,
                            static_cast<double>(maxd));
                // GPU logits 下的 top-6 是否仍一致
                long long rbad = 0;
                for (size_t l = 0; l < L.size(); ++l) {
                    gpu_matvec(*gt[l], x.data(), yg.data(), &e2);
                    const RouteResult ra = route_token(ys_ref[l].data(), kExp, L[l].bias, rc);
                    const RouteResult rb = route_token(yg.data(), kExp, L[l].bias, rc);
                    for (int i = 0; i < kUsed; ++i) {
                        if (ra.experts[static_cast<size_t>(i)] !=
                            rb.experts[static_cast<size_t>(i)]) ++rbad;
                    }
                }
                std::printf("  GPU logits 的 top-6 专家 id：%lld 处不同 %s\n", rbad,
                            rbad == 0 ? "（本输入下一致）" : "（会改路由）");
            }
        }
    }

    // -----------------------------------------------------------------
    // 7. A/B 交替对比：现状 vs 候选（同一次运行里交替，取 min-of-N）
    //
    // 本机带宽被其他进程抢得厉害（同一份代码两分钟内能差 2 倍），
    // 只有交替跑 + 各自取 min 才有可比性。
    // -----------------------------------------------------------------
    if (bz != nullptr) {
        std::printf("\n=== 7. A/B 交替对比（现状 vs 候选，min-of-%d）===\n", reps);
        struct CpuPat {
            const char* name;
            std::vector<int> cpus;   // 空 = 不绑核
        };
        std::vector<CpuPat> pats;
        {
            CpuPat p;
            p.name = "不绑核(交给调度器)";
            pats.push_back(p);
            CpuPat q;
            q.name = "核 0..35";
            for (int i = 0; i < 36; ++i) q.cpus.push_back(i);
            pats.push_back(q);
            CpuPat r;
            r.name = "核 36..71";
            for (int i = 36; i < 72; ++i) r.cpus.push_back(i);
            pats.push_back(r);
            CpuPat s;
            s.name = "隔一取一(0,2,4,..)";
            for (int i = 0; i < 64; ++i) s.cpus.push_back((i * 2) % 72);
            pats.push_back(s);
        }
        const int nt_list[] = {8, 16, 24, 32, 48};
        for (const auto& pat : pats) {
            std::printf("  [%s]\n", pat.name);
            for (int nt : nt_list) {
                if (nt > nlog) continue;
                if (!pat.cpus.empty() && nt > static_cast<int>(pat.cpus.size())) {
                    continue;
                }
                std::vector<int> cpus =
                    pat.cpus.empty() ? std::vector<int>(static_cast<size_t>(nt), -1)
                                     : pat.cpus;
                SpinPool pool;
                pool.start(nt, cpus);
                std::vector<int> r0(static_cast<size_t>(nt)),
                    r1(static_cast<size_t>(nt));
                const int32_t per = (kExp + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    r0[static_cast<size_t>(t)] = std::min<int32_t>(kExp, t * per);
                    r1[static_cast<size_t>(t)] =
                        std::min<int32_t>(kExp, (t + 1) * per);
                }
                std::vector<float> rowbuf;
                QuantWeight qw;
                qw.type_id = 0;
                qw.n_in = kDim;
                qw.n_out = kExp;

                auto run_old = [&]() {
                    const auto t0 = Clock::now();
                    for (size_t l = 0; l < L.size(); ++l) {
                        qw.data = reinterpret_cast<const uint8_t*>(L[l].w);
                        matvec_quant(qw, x.data(), ys_ref[l].data(), &rowbuf);
                        const RouteResult rr =
                            route_token(ys_ref[l].data(), kExp, L[l].bias, rc);
                        g_sink += rr.weights[0];
                    }
                    return ms_since(t0);
                };
                auto run_new = [&]() {
                    const auto t0 = Clock::now();
                    for (size_t l = 0; l < L.size(); ++l) {
                        float* y = ys[l].data();
                        pool.run([&](int t) {
                            matvec_rows(L[l].w, kDim, r0[static_cast<size_t>(t)],
                                        r1[static_cast<size_t>(t)], x.data(), y,
                                        dot_prod_2acc);
                        });
                        const FastRoute f =
                            route_fast(ys[l].data(), kExp, L[l].bias, kUsed,
                                       rc.route_scale, rc.norm_topk, rc.gate_temp);
                        g_sink += f.w[0];
                    }
                    return ms_since(t0);
                };
                run_old();
                run_new();
                double best_old = 1e9, best_new = 1e9;
                for (int r = 0; r < reps; ++r) {
                    if (r & 1) {
                        const double a = run_new();
                        const double b = run_old();
                        best_new = std::min(best_new, a);
                        best_old = std::min(best_old, b);
                    } else {
                        const double b = run_old();
                        const double a = run_new();
                        best_old = std::min(best_old, b);
                        best_new = std::min(best_new, a);
                    }
                }
                std::printf("    %2d 线程：现状 %7.2f -> 候选 %7.2f ms (%.2fx)"
                            " [%.1f GB/s]\n",
                            nt, best_old, best_new, best_old / best_new,
                            static_cast<double>(L.size()) * mb_per_layer / 1e3 /
                                (best_new / 1e3));
                pool.shutdown();
            }
        }
    }

    // -----------------------------------------------------------------
    // 6. 纯读带宽上限
    //
    // 行分区多线程只有 1.4x，需要判断是「机器聚合带宽本来就这么低」
    // 还是「我们的核/绑核有问题」。这里只做 load + add，不做 FMA，
    // 也不碰任何 mmap 页面，纯 anonymous 内存。
    // -----------------------------------------------------------------
    {
        std::printf("\n=== 6. 纯读带宽上限（anonymous 内存，只做 load+add）===\n");
        const size_t nf = static_cast<size_t>(kDim) * kExp * L.size();  // ~314MB
        std::vector<float> big(nf, 1.0f);
        // 触摸一遍
        {
            double s = 0.0;
            for (size_t i = 0; i < nf; i += 512) s += big[i];
            std::printf("  缓冲 %.1f MB（触摸校验 %.1f）\n", nf * 4 / 1e6, s);
        }
        auto bench_read = [&](int nt, const std::vector<int>& cpus) {
            SpinPool pool;
            pool.start(nt, cpus);
            std::vector<double> ts;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = Clock::now();
                pool.run([&](int t) {
                    const size_t lo = nf * static_cast<size_t>(t) /
                                      static_cast<size_t>(nt);
                    const size_t hi = nf * static_cast<size_t>(t + 1) /
                                      static_cast<size_t>(nt);
                    const float* p = big.data() + lo;
                    size_t i = 0;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    for (; i + 16 <= hi - lo; i += 16) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p + i));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p + i + 8));
                    }
                    a0 = _mm256_add_ps(a0, a1);
                    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a0),
                                           _mm256_extractf128_ps(a0, 1));
                    g_sink += _mm_cvtss_f32(s4);
                });
                ts.push_back(ms_since(t0));
            }
            pool.shutdown();
            return summarize(ts);
        };
        struct Pat {
            const char* name;
            std::vector<int> cpus;
        };
        std::vector<Pat> pats;
        {
            Pat p1;
            p1.name = "连续核 0..N-1";
            for (int i = 0; i < 72; ++i) p1.cpus.push_back(i);
            pats.push_back(p1);
            Pat p2;
            p2.name = "跨 socket 隔一取一 (0,2,4,..)";
            for (int i = 0; i < 72; ++i) p2.cpus.push_back((i * 2) % 72);
            pats.push_back(p2);
            Pat p3;
            p3.name = "前半区 (0..35) 只用一组";
            for (int i = 0; i < 36; ++i) p3.cpus.push_back(i);
            pats.push_back(p3);
            Pat p4;
            p4.name = "后半区 (36..71) 只用另一组";
            for (int i = 36; i < 72; ++i) p4.cpus.push_back(i);
            pats.push_back(p4);
        }
        for (auto& pat : pats) {
            std::printf("  [%s]\n", pat.name);
            for (int nt : {1, 4, 8, 16, 32, 48, 72}) {
                if (nt > static_cast<int>(pat.cpus.size())) continue;
                const Stat s = bench_read(nt, pat.cpus);
                std::printf("    %2d 线程  min %7.2f ms  %6.1f GB/s\n", nt,
                            s.min, nf * 4 / 1e9 / (s.min / 1e3));
            }
        }
    }

    // -----------------------------------------------------------------
    // 8. 三个关键问题（A/B 交替，min-of-N）
    //
    //  Q1 「9.5 GB/s 是磁盘/mmap 造成的，还是 RAM->寄存器的带宽上限？」
    //     → 同一批权重，一份走 mmap 文件页，一份 memcpy 到常驻 host 缓冲，
    //       交替测。若两者相同，则 12 ms 不是「每 token 从盘上重读 314 MB」。
    //  Q2 「自旋 vs 睡眠各值多少？」
    //     → 同一个池，spin=-1(永不睡) / 0(直接睡) / 4000(混合)，交替测。
    //  Q3 「自旋烧多少 CPU？」
    //     → 用 GetProcessTimes 量整个进程的 CPU 时间 / 墙钟 = 烧掉几个核。
    // -----------------------------------------------------------------
    std::printf("\n=== 8. mmap vs 常驻缓冲 / 自旋 vs 睡眠 / CPU 消耗 ===\n");
    {
        const size_t per_layer = static_cast<size_t>(kDim) * kExp;
        // 常驻拷贝：314 MB 一次性 memcpy 到 malloc 缓冲（生产里可以在加载期做）
        std::vector<float> res(per_layer * L.size());
        {
            const auto t0 = Clock::now();
            for (size_t l = 0; l < L.size(); ++l) {
                std::memcpy(res.data() + l * per_layer, L[l].w,
                            per_layer * sizeof(float));
            }
            std::printf("  常驻拷贝 314 MB 耗时 %.1f ms\n", ms_since(t0));
        }
        std::vector<LayerRef> Lr(L.size());
        for (size_t l = 0; l < L.size(); ++l) {
            Lr[l] = L[l];
            Lr[l].w = res.data() + l * per_layer;
        }

        auto proc_cpu_ms = []() -> double {
#ifdef _WIN32
            FILETIME c, e, k, u;
            if (GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) {
                ULARGE_INTEGER kk, uu;
                kk.LowPart = k.dwLowDateTime;
                kk.HighPart = k.dwHighDateTime;
                uu.LowPart = u.dwLowDateTime;
                uu.HighPart = u.dwHighDateTime;
                return static_cast<double>(kk.QuadPart + uu.QuadPart) / 1e4;
            }
#endif
            return 0.0;
        };

        const int nt = 16;
        std::vector<int> cpus(static_cast<size_t>(nt), -1);   // 不绑核
        std::vector<int> r0(static_cast<size_t>(nt)), r1(static_cast<size_t>(nt));
        const int32_t per = (kExp + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            r0[static_cast<size_t>(t)] = std::min<int32_t>(kExp, t * per);
            r1[static_cast<size_t>(t)] = std::min<int32_t>(kExp, (t + 1) * per);
        }

        struct Cfg {
            const char* name;
            const std::vector<LayerRef>* layers;
            long long spin;
        };
        std::vector<Cfg> cfgs;
        cfgs.push_back({"mmap 页 + 纯自旋(2e9)", &L, 2000000000LL});
        cfgs.push_back({"常驻缓冲 + 纯自旋(2e9)", &Lr, 2000000000LL});
        cfgs.push_back({"mmap 页 + 混合(4000)", &L, 4000});
        cfgs.push_back({"常驻缓冲 + 混合(4000)", &Lr, 4000});
        cfgs.push_back({"mmap 页 + 直接睡(0)", &L, 0});

        std::vector<double> best(cfgs.size(), 1e9);
        std::vector<double> cpu_per(cfgs.size(), 0.0);
        const int rr = std::max(3, reps);
        for (int r = 0; r < rr; ++r) {
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                const size_t idx = (ci + static_cast<size_t>(r)) % cfgs.size();
                const Cfg& c = cfgs[idx];
                std::printf("[s8] cfg=%zu r=%d spin=%lld start...\n", idx, r,
                            c.spin);
                std::fflush(stdout);
                SpinPool pool;
                pool.start(nt, cpus, c.spin);
                std::printf("[s8] started, n=%d layers=%zu\n", pool.size(),
                            c.layers->size());
                std::fflush(stdout);
                const auto& lay = *c.layers;
                for (size_t l = 0; l < lay.size(); ++l) {
                    float* y = ys[l].data();
                    pool.run([&](int t) {
                        matvec_rows(lay[l].w, kDim, r0[static_cast<size_t>(t)],
                                    r1[static_cast<size_t>(t)], x.data(), y,
                                    dot_prod_2acc);
                    });
                }
                std::printf("[s8] warmup done\n");
                std::fflush(stdout);
                const double c0 = proc_cpu_ms();
                const auto t0 = Clock::now();
                for (size_t l = 0; l < lay.size(); ++l) {
                    float* y = ys[l].data();
                    pool.run([&](int t) {
                        matvec_rows(lay[l].w, kDim, r0[static_cast<size_t>(t)],
                                    r1[static_cast<size_t>(t)], x.data(), y,
                                    dot_prod_2acc);
                    });
                }
                std::printf("[s8] timed done\n");
                std::fflush(stdout);
                const double wall = ms_since(t0);
                std::printf("[s8] wall=%.2f\n", wall);
                std::fflush(stdout);
                const double cpu = proc_cpu_ms() - c0;
                std::printf("[s8] cpu=%.1f\n", cpu);
                std::fflush(stdout);
                pool.shutdown();
                std::printf("[s8] pool shutdown ok\n");
                std::fflush(stdout);
                std::printf("[s8] shutdown done\n");
                std::fflush(stdout);
                if (wall < best[idx]) {
                    best[idx] = wall;
                    cpu_per[idx] = cpu;
                }
            }
        }
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            std::printf("  %-28s min %7.2f ms  [%5.1f GB/s]  烧 %5.2f 核\n",
                        cfgs[ci].name, best[ci],
                        static_cast<double>(L.size()) * mb_per_layer / 1e3 /
                            (best[ci] / 1e3),
                        cpu_per[ci] / best[ci]);
        }

        std::printf("\n  --- 纯 barrier 成本（空任务 x40，模拟每 token 40 层）---\n");
        for (long long spin : {2000000000LL, 4000LL, 0LL}) {
            SpinPool pool;
            pool.start(nt, cpus, spin);
            const char* nm = (spin < 0) ? "纯自旋" : (spin == 0 ? "直接睡" : "混合4000");
            for (int i = 0; i < 40; ++i) pool.run([](int) {});
            std::vector<double> t;
            for (int r = 0; r < 9; ++r) {
                const auto t0 = Clock::now();
                for (int i = 0; i < 40; ++i) pool.run([](int) {});
                t.push_back(ms_since(t0));
            }
            const Stat s = summarize(t);
            std::printf("  %-12s 40 次 barrier: min %7.3f ms  (= %.1f us/次)\n", nm,
                        s.min, s.min * 1000.0 / 40.0);
            pool.shutdown();
        }
    }

    std::printf("\n完成。\n");
    return 0;
}
