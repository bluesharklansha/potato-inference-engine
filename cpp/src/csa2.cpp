// ============================================================================
// csa2.cpp
// ============================================================================
#include "csa2.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>
#include <limits>
#include <numeric>

#if defined(_MSC_VER) || defined(__x86_64__)
#include <immintrin.h>
#define CSA2_PAUSE() _mm_pause()
#else
#define CSA2_PAUSE() ((void)0)
#endif

namespace dsv41 {

namespace {

/// kernel.py 用 -1e30 而不是 -inf 作为分数下界。
/// 原因（源码注释）：全 -1 的行会算出 exp(-inf - (-inf)) = NaN。
/// 用有限下界时这类行输出全零，与训练 kernel 的约定一致。
constexpr float kNegHuge = -1e30f;

}  // namespace


namespace {

/// 稀疏 attention 的线程数（DSV41_ATTN_THREADS 可覆盖）。
int attn_threads() {
    static const int k = [] {
        const char* v = std::getenv("DSV41_ATTN_THREADS");
        int n = (v != nullptr) ? std::atoi(v) : 0;
        if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
        if (n > 32) n = 32;
        if (n < 1) n = 1;
        return n;
    }();
    return k;
}

/// 注意力在线 softmax 更新（沿 d 向量化，逐位保持：先 mul 后 add，不用 FMA）
inline void attn_rescale_axpy(float* oh, const float* kvt, float sc, float w,
                              int32_t head_dim) {
    int32_t d = 0;
#if defined(__AVX2__)
    const __m256 vsc = _mm256_set1_ps(sc);
    const __m256 vw = _mm256_set1_ps(w);
    for (; d + 8 <= head_dim; d += 8) {
        const __m256 vo = _mm256_loadu_ps(oh + d);
        const __m256 vk = _mm256_loadu_ps(kvt + d);
        _mm256_storeu_ps(
            oh + d,
            _mm256_add_ps(_mm256_mul_ps(vo, vsc), _mm256_mul_ps(vw, vk)));
    }
#endif
    for (; d < head_dim; ++d) oh[d] = oh[d] * sc + w * kvt[d];
}

inline void attn_scale(float* oh, float inv, int32_t head_dim) {
    int32_t d = 0;
#if defined(__AVX2__)
    const __m256 vi = _mm256_set1_ps(inv);
    for (; d + 8 <= head_dim; d += 8) {
        _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), vi));
    }
#endif
    for (; d < head_dim; ++d) oh[d] *= inv;
}

/// 常驻线程池（按 (query, head) 任务动态领取）。
///
/// 为什么不用「每次调用 spawn N 个 std::thread」：
///   7ae95a9 版本每层调一次 → 每 token 40 次 x 31 线程创建，实测 decode
///   attn.core 13.5 ms → 230 ms（纯创建/回收开销）。线程池只在首次调用时
///   建 n-1 个 worker，之后用原子计数器派任务。
///
/// 正确性：每个任务 (m,h) 的算术与串行完全一致（同一函数体按任务拆），
/// 任务之间独立，领取顺序不影响结果。
class AttnPool {
public:
    static AttnPool& instance() {
        // 故意 new 不释放：worker 线程是 joinable 的，静态析构会 terminate；
        // 也与 RoutePool 的做法一致。
        static AttnPool* p = new AttnPool();
        return *p;
    }

    void parallel_for(int64_t n,
                      const std::function<void(int64_t, int64_t)>& fn) {
        const int nt = attn_threads();
        if (nt <= 1 || n < 64) {
            fn(int64_t(0), n);
            return;
        }
        ensure_started(nt);
        const int32_t total = static_cast<int32_t>(n);
        job_ = &fn;
        n_ = total;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        work();
        for (;;) {
            if (done_.load(std::memory_order_acquire) >= n_workers_ - 1) break;
            CSA2_PAUSE();
        }
        job_ = nullptr;
    }

private:
    void ensure_started(int nt) {
        if (started_) return;
        n_workers_ = nt;
        workers_.reserve(static_cast<size_t>(nt - 1));
        for (int32_t i = 1; i < nt; ++i) {
            workers_.emplace_back([this]() { worker(); });
        }
        started_ = true;
    }

    void work() {
        for (;;) {
            const int32_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_) break;
            (*job_)(i, i + 1);
        }
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            bool changed = false;
            for (int32_t k = 0; k < 40000; ++k) {
                if (gen_.load(std::memory_order_acquire) != seen) {
                    changed = true;
                    break;
                }
                CSA2_PAUSE();
            }
            if (!changed) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_acquire) != seen;
                });
            }
            seen = gen_.load(std::memory_order_acquire);
            work();
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    AttnPool() = default;
    AttnPool(const AttnPool&) = delete;
    AttnPool& operator=(const AttnPool&) = delete;

    bool started_ = false;
    int32_t n_workers_ = 1;
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    int32_t n_ = 0;
    std::atomic<int32_t> next_{0};
    std::atomic<int32_t> done_{0};
    std::atomic<uint64_t> gen_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
};

/// 按 [0,n) 分块并行（任务数很小时不并行，省线程开销）。
template <typename Fn>
void attn_parallel(int64_t n, Fn&& fn) {
    AttnPool::instance().parallel_for(
        n, [&fn](int64_t a, int64_t b) { fn(a, b); });
}

}  // namespace

/// 供 attention_forward.cpp 的 sparse_attn_batch 复用同一个线程池。
void attn_parallel_ranges(
    int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
    AttnPool::instance().parallel_for(n, fn);
}

void sparse_attn(const float* q, const float* kv, const float* attn_sink,
                 const int32_t* topk_idxs, int32_t n_queries, int32_t n_kv,
                 int32_t n_heads, int32_t head_dim, int32_t topk,
                 float softmax_scale, float* out) {
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t total = static_cast<int64_t>(n_queries) * n_heads;

    // 并行化：每个 (query, head) 完全独立（smax/ssum/oh 都是自己的），
    // 所以按 (m,h) 拆分——每个 (m,h) 内部仍是 t 递增、d 递增的原次序，
    // 结果与串行版逐位相同。
    attn_parallel(total, [&](int64_t b0, int64_t b1) {
        for (int64_t ji = b0; ji < b1; ++ji) {
            const int32_t m = static_cast<int32_t>(ji / n_heads);
            const int32_t h = static_cast<int32_t>(ji % n_heads);
            const float* qh = q + static_cast<int64_t>(m) * q_stride +
                              static_cast<int64_t>(h) * head_dim;
            float* oh = out + static_cast<int64_t>(m) * q_stride +
                        static_cast<int64_t>(h) * head_dim;
            const int32_t* row = topk_idxs + static_cast<int64_t>(m) * topk;

            float smax = kNegHuge;
            float ssum = 0.0f;
            std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));

            for (int32_t t = 0; t < topk; ++t) {
                const int32_t kvi = row[t];
                if (kvi < 0 || kvi >= n_kv) continue;   // -1 表示无内容
                const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;

                float acc = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    acc += qh[d] * kvt[d];
                }
                const float sv = acc * softmax_scale;

                const float new_max = std::max(smax, sv);
                const float sc = std::exp(smax - new_max);
                const float w = std::exp(sv - new_max);
                ssum = ssum * sc + w;
                attn_rescale_axpy(oh, kvt, sc, w, head_dim);
                smax = new_max;
            }

            const float sink = attn_sink ? attn_sink[h] : kNegHuge;
            ssum += std::exp(sink - smax);

            if (ssum > 0.0f) {
                const float inv = 1.0f / ssum;
                attn_scale(oh, inv, head_dim);
            } else {
                std::memset(oh, 0,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
    });
}

void window_topk_idxs(int32_t window_size, int32_t seqlen, int64_t start_pos,
                      std::vector<int32_t>* out, int32_t* out_width) {
    if (!out || !out_width) return;

    if (start_pos == 0) {
        // ---- prefill：每个 query 一行，各自看到自己的因果窗口 ----
        const int32_t width = std::min(seqlen, window_size);
        *out_width = width;
        out->assign(static_cast<size_t>(seqlen) * width, -1);

        for (int32_t t = 0; t < seqlen; ++t) {
            int32_t* row = out->data() + static_cast<int64_t>(t) * width;
            // idxs = (t - window_size + 1).clamp(0) + arange(width)
            const int32_t base = std::max(0, t - window_size + 1);
            for (int32_t i = 0; i < width; ++i) {
                const int32_t v = base + i;
                row[i] = (v > t) ? -1 : v;
            }
        }
    } else {
        // ---- decode：单个 query 看整个环，从最旧的开始列 ----
        const int32_t width = window_size;
        *out_width = width;
        out->assign(static_cast<size_t>(width), -1);
        const int32_t oldest = static_cast<int32_t>(start_pos % window_size) + 1;
        int32_t w = 0;
        for (int32_t i = oldest; i < window_size; ++i) {
            (*out)[static_cast<size_t>(w++)] =
                (i > start_pos) ? -1 : i;
        }
        for (int32_t i = 0; i < oldest; ++i) {
            (*out)[static_cast<size_t>(w++)] = (i > start_pos) ? -1 : i;
        }
    }
}

void select_candidate_blocks(const float* logits, const int32_t* compress_lens,
                             int32_t n_queries, int32_t n_positions,
                             int32_t topk_blocks, int32_t block_size,
                             std::vector<uint8_t>* mask) {
    if (!mask || n_positions <= 0 || block_size <= 0) return;

    // 向上取整到整块数（对应 F.pad(..., value=-inf)）
    const int32_t num_blocks = (n_positions + block_size - 1) / block_size;
    mask->assign(static_cast<size_t>(n_queries) * n_positions, 0);

    std::vector<float> block_score(static_cast<size_t>(num_blocks), kNegHuge);
    std::vector<int32_t> order(static_cast<size_t>(num_blocks), 0);

    for (int32_t q = 0; q < n_queries; ++q) {
        const float* lg = logits + static_cast<int64_t>(q) * n_positions;

        // ---- 每块取块内最高分；尾部不足块的填 -inf ----
        std::fill(block_score.begin(), block_score.end(), kNegHuge);
        for (int32_t b = 0; b < num_blocks; ++b) {
            float mx = kNegHuge;
            const int32_t lo = b * block_size;
            const int32_t hi = std::min(n_positions, lo + block_size);
            for (int32_t p = lo; p < hi; ++p) mx = std::max(mx, lg[p]);
            block_score[static_cast<size_t>(b)] = mx;
        }

        // ---- 最新那个未填满的块强制保留 ----
        // 源码注释：它装着最近的 token，但可能被更早的完整块压过
        if (compress_lens) {
            const int32_t last = (compress_lens[q] - 1) / block_size;
            if (last >= 0 && last < num_blocks) {
                block_score[static_cast<size_t>(last)] =
                    std::numeric_limits<float>::infinity();
            }
        }

        // ---- 取 top-block，分数仍是 -inf 的丢弃（不可达）----
        std::iota(order.begin(), order.end(), int32_t{0});
        const int32_t take = std::min(topk_blocks, num_blocks);
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
                          [&](int32_t a, int32_t b) {
                              const float va = block_score[static_cast<size_t>(a)];
                              const float vb = block_score[static_cast<size_t>(b)];
                              if (va != vb) return va > vb;
                              return a < b;
                          });

        uint8_t* mrow = mask->data() + static_cast<int64_t>(q) * n_positions;
        for (int32_t i = 0; i < take; ++i) {
            const int32_t b = order[static_cast<size_t>(i)];
            // 分数为 -inf 表示不可达，不保留
            if (block_score[static_cast<size_t>(b)] == kNegHuge &&
                !(compress_lens && b == (compress_lens[q] - 1) / block_size)) {
                continue;
            }
            const int32_t lo = b * block_size;
            const int32_t hi = std::min(n_positions, lo + block_size);
            for (int32_t p = lo; p < hi; ++p) mrow[p] = 1;
        }
    }
}

void indexer_scores(const float* q_index, const float* k_index,
                    const float* weights, int32_t n_queries, int32_t n_positions,
                    int32_t n_index_heads, int32_t index_head_dim,
                    float /*softmax_scale*/, float* out_scores) {
    if (!q_index || !k_index || !weights || !out_scores) return;

    for (int32_t s = 0; s < n_queries; ++s) {
        const float* qs = q_index +
            static_cast<int64_t>(s) * n_index_heads * index_head_dim;
        const float* ws = weights + static_cast<int64_t>(s) * n_index_heads;
        float* oscore = out_scores + static_cast<int64_t>(s) * n_positions;

        for (int32_t t = 0; t < n_positions; ++t) oscore[t] = 0.0f;

        for (int32_t h = 0; h < n_index_heads; ++h) {
            const float* qh = qs + static_cast<int64_t>(h) * index_head_dim;
            const float wh = ws[h];
            for (int32_t t = 0; t < n_positions; ++t) {
                const float* kt = k_index + static_cast<int64_t>(t) * index_head_dim;
                float acc = 0.0f;
                for (int32_t d = 0; d < index_head_dim; ++d) {
                    acc += static_cast<float>(qh[d]) * kt[d];
                }
                // 源码：index_score = (index_score.relu_() * weights).sum(dim=2)
                // relu 在乘权重**之前**
                const float s0 = static_cast<float>(acc);
                const float relu = s0 > 0.0f ? s0 : 0.0f;
                oscore[t] += relu * wh;
            }
        }
    }
}

void indexer_topk(const float* scores, int32_t n_queries, int32_t n_positions,
                  int32_t index_topk, int32_t compress_len, int32_t offset,
                  std::vector<int32_t>* out, int32_t* out_width) {
    if (!out || !out_width) return;

    const int32_t take = std::min(index_topk, n_positions);
    *out_width = take;
    out->assign(static_cast<size_t>(n_queries) * take, -1);

    std::vector<int32_t> order(static_cast<size_t>(n_positions), 0);

    for (int32_t q = 0; q < n_queries; ++q) {
        const float* sc = scores + static_cast<int64_t>(q) * n_positions;

        std::iota(order.begin(), order.end(), int32_t{0});
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (sc[a] != sc[b]) return sc[a] > sc[b];
                              return a < b;
                          });

        // 再按位置升序（源码 .sort(dim=-1)）
        std::vector<int32_t> picked(order.begin(), order.begin() + take);
        std::sort(picked.begin(), picked.end());

        int32_t* row = out->data() + static_cast<int64_t>(q) * take;
        for (int32_t i = 0; i < take; ++i) {
            const int32_t p = picked[static_cast<size_t>(i)];
            // where(idxs < compress_lens, idxs + offset, -1)
            row[i] = (p < compress_len) ? (p + offset) : -1;
        }
    }
}

}  // namespace dsv41
