// probe_ops_attn.cpp -- sparse_attn / sparse_attn_batch 探针
//
// 同进程：库实现 vs 标量参考实现的逐位对拍 + 计时。
// 线程数由 DSV41_ATTN_THREADS 控制（在进程启动时读一次）。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dsv41 {

void sparse_attn(const float* q, const float* kv, const float* attn_sink,
                 const int32_t* topk_idxs, int32_t n_queries, int32_t n_kv,
                 int32_t n_heads, int32_t head_dim, int32_t topk,
                 float softmax_scale, float* out);

void sparse_attn_batch(const float* q, const float* kv, const float* attn_sink,
                       const int32_t* idx, int32_t idx_stride, int32_t n_q,
                       int32_t n_kv, int32_t n_heads, int32_t head_dim,
                       int32_t width, float softmax_scale, float* out,
                       float* smax_all, float* ssum_all);

}  // namespace dsv41

using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point a) {
    return std::chrono::duration<double, std::micro>(Clock::now() - a).count();
}

namespace {

constexpr float kNegHuge = -1e30f;

// 原串行实现（逐字复制）
void ref_sparse_attn(const float* q, const float* kv, const float* attn_sink,
                     const int32_t* topk_idxs, int32_t n_queries, int32_t n_kv,
                     int32_t n_heads, int32_t head_dim, int32_t topk,
                     float softmax_scale, float* out) {
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t total = static_cast<int64_t>(n_queries) * n_heads;
    for (int64_t ji = 0; ji < total; ++ji) {
        const int32_t m = static_cast<int32_t>(ji / n_heads);
        const int32_t h = static_cast<int32_t>(ji % n_heads);
        const float* qh = q + static_cast<int64_t>(m) * q_stride +
                          static_cast<int64_t>(h) * head_dim;
        float* oh = out + static_cast<int64_t>(m) * q_stride +
                    static_cast<int64_t>(h) * head_dim;
        const int32_t* row = topk_idxs + static_cast<int64_t>(m) * topk;
        float smax = kNegHuge;
        float ssum = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        for (int32_t t = 0; t < topk; ++t) {
            const int32_t kvi = row[t];
            if (kvi < 0 || kvi >= n_kv) continue;
            const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;
            float acc = 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) acc += qh[d] * kvt[d];
            const float sv = acc * softmax_scale;
            const float new_max = std::max(smax, sv);
            const float sc = std::exp(smax - new_max);
            const float w = std::exp(sv - new_max);
            ssum = ssum * sc + w;
            for (int32_t d = 0; d < head_dim; ++d) {
                oh[d] = oh[d] * sc + w * kvt[d];
            }
            smax = new_max;
        }
        const float sink = attn_sink ? attn_sink[h] : kNegHuge;
        ssum += std::exp(sink - smax);
        if (ssum > 0.0f) {
            const float inv = 1.0f / ssum;
            for (int32_t d = 0; d < head_dim; ++d) oh[d] *= inv;
        } else {
            for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        }
    }
}

void ref_sparse_attn_batch(const float* q, const float* kv,
                           const float* attn_sink, const int32_t* idx,
                           int32_t idx_stride, int32_t n_q, int32_t n_kv,
                           int32_t n_heads, int32_t head_dim, int32_t width,
                           float softmax_scale, float* out, float* smax_all,
                           float* ssum_all) {
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t total = static_cast<int64_t>(n_q) * n_heads;
    for (int64_t ji = 0; ji < total; ++ji) {
        const int32_t m = static_cast<int32_t>(ji / n_heads);
        const int32_t h = static_cast<int32_t>(ji % n_heads);
        const float* qh = q + static_cast<int64_t>(m) * q_stride +
                          static_cast<int64_t>(h) * head_dim;
        float* oh = out + static_cast<int64_t>(m) * q_stride +
                    static_cast<int64_t>(h) * head_dim;
        const int32_t* row = idx + static_cast<int64_t>(m) * idx_stride;
        float smax = kNegHuge;
        float ssum = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        for (int32_t t = 0; t < width; ++t) {
            const int32_t kvi = row[t];
            if (kvi < 0 || kvi >= n_kv) continue;
            const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;
            float acc = 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) acc += qh[d] * kvt[d];
            const float sv = acc * softmax_scale;
            const float new_max = std::max(smax, sv);
            const float sc = std::exp(smax - new_max);
            const float w = std::exp(sv - new_max);
            ssum = ssum * sc + w;
            for (int32_t d = 0; d < head_dim; ++d) {
                oh[d] = oh[d] * sc + w * kvt[d];
            }
            smax = new_max;
        }
        const float sink = attn_sink ? attn_sink[h] : kNegHuge;
        ssum += std::exp(sink - smax);
        if (ssum > 0.0f) {
            const float inv = 1.0f / ssum;
            for (int32_t d = 0; d < head_dim; ++d) oh[d] *= inv;
        } else {
            for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        }
        if (smax_all) smax_all[ji] = smax;
        if (ssum_all) ssum_all[ji] = ssum;
    }
}

uint32_t g_seed = 0x9e3779b9u;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    const float u = static_cast<float>(g_seed >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

int bits_diff(const float* a, const float* b, int64_t n) {
    int bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) ++bad;
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        }
    }
    const char* th = std::getenv("DSV41_ATTN_THREADS");
    std::printf("DSV41_ATTN_THREADS=%s\n", th ? th : "(default)");

    const int32_t heads = 64;
    const int32_t hd = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int32_t n_kv = 768;
    std::vector<float> kv(static_cast<size_t>(n_kv) * hd);
    for (auto& v : kv) v = rnd(-1.0f, 1.0f);
    std::vector<float> sink(static_cast<size_t>(heads));
    for (auto& v : sink) v = rnd(-2.0f, 2.0f);

    // ---- 场景 A：decode 形状（n_q=1, width=128）----
    {
        const int32_t n_q = 1, width = 128;
        std::vector<float> q(static_cast<size_t>(n_q) * heads * hd);
        for (auto& v : q) v = rnd(-1.0f, 1.0f);
        std::vector<int32_t> idxs(static_cast<size_t>(n_q) * width);
        for (int32_t t = 0; t < width; ++t)
            idxs[t] = (t < 4) ? -1 : (t * 7) % n_kv;  // 留下可见集
        std::vector<float> o_ref(static_cast<size_t>(n_q) * heads * hd);
        std::vector<float> o_lib(o_ref.size());
        ref_sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), n_q,
                        n_kv, heads, hd, width, scale, o_ref.data());
        dsv41::sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), n_q,
                           n_kv, heads, hd, width, scale, o_lib.data());
        const int bad = bits_diff(o_ref.data(), o_lib.data(),
                                  static_cast<int64_t>(o_ref.size()));
        std::vector<double> tr, tn;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ref_sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(), n_q,
                            n_kv, heads, hd, width, scale, o_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::sparse_attn(q.data(), kv.data(), sink.data(), idxs.data(),
                               n_q, n_kv, heads, hd, width, scale, o_lib.data());
            tn.push_back(us_since(t0));
        }
        std::sort(tr.begin(), tr.end());
        std::sort(tn.begin(), tn.end());
        std::printf("decode sparse_attn bad_bits=%d ref_med_us=%.1f lib_med_us=%.1f ratio=%.2f\n",
                    bad, tr[tr.size() / 2], tn[tn.size() / 2],
                    tr[tr.size() / 2] / (tn[tn.size() / 2] + 1e-9));
    }

    // ---- 场景 B/C：prefill 形状（n_q=16 / 200, width=512）----
    for (int32_t n_q : {16, 200}) {
        const int32_t width = 512;
        const int32_t stride = width;
        std::vector<float> q(static_cast<size_t>(n_q) * heads * hd);
        for (auto& v : q) v = rnd(-1.0f, 1.0f);
        std::vector<int32_t> idx(static_cast<size_t>(n_q) * stride, -1);
        for (int32_t m = 0; m < n_q; ++m) {
            const int32_t visible = std::min(width, 64 + m);
            for (int32_t t = 0; t < visible; ++t) {
                idx[static_cast<size_t>(m) * stride + t] =
                    (t * 13 + m * 5) % n_kv;
            }
        }
        std::vector<float> o_ref(static_cast<size_t>(n_q) * heads * hd);
        std::vector<float> o_lib(o_ref.size());
        std::vector<float> sm_ref(static_cast<size_t>(n_q) * heads);
        std::vector<float> sm_lib(sm_ref.size());
        std::vector<float> ss_ref(sm_ref.size());
        std::vector<float> ss_lib(sm_ref.size());
        ref_sparse_attn_batch(q.data(), kv.data(), sink.data(), idx.data(),
                              stride, n_q, n_kv, heads, hd, width, scale,
                              o_ref.data(), sm_ref.data(), ss_ref.data());
        dsv41::sparse_attn_batch(q.data(), kv.data(), sink.data(), idx.data(),
                                 stride, n_q, n_kv, heads, hd, width, scale,
                                 o_lib.data(), sm_lib.data(), ss_lib.data());
        const int bad_o = bits_diff(o_ref.data(), o_lib.data(),
                                    static_cast<int64_t>(o_ref.size()));
        const int bad_m = bits_diff(sm_ref.data(), sm_lib.data(),
                                    static_cast<int64_t>(sm_ref.size()));
        const int bad_s = bits_diff(ss_ref.data(), ss_lib.data(),
                                    static_cast<int64_t>(ss_ref.size()));
        // 两次调用（确定性）
        std::vector<float> o_lib2(o_ref.size());
        dsv41::sparse_attn_batch(q.data(), kv.data(), sink.data(), idx.data(),
                                 stride, n_q, n_kv, heads, hd, width, scale,
                                 o_lib2.data(), nullptr, nullptr);
        const int nondet = bits_diff(o_lib.data(), o_lib2.data(),
                                     static_cast<int64_t>(o_lib.size()));
        std::vector<double> tr, tn;
        const int r_eff = (n_q >= 200) ? std::max(2, reps / 4) : reps;
        for (int r = 0; r < r_eff; ++r) {
            auto t0 = Clock::now();
            ref_sparse_attn_batch(q.data(), kv.data(), sink.data(), idx.data(),
                                  stride, n_q, n_kv, heads, hd, width, scale,
                                  o_ref.data(), sm_ref.data(), ss_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::sparse_attn_batch(q.data(), kv.data(), sink.data(),
                                     idx.data(), stride, n_q, n_kv, heads, hd,
                                     width, scale, o_lib.data(), sm_lib.data(),
                                     ss_lib.data());
            tn.push_back(us_since(t0));
        }
        std::sort(tr.begin(), tr.end());
        std::sort(tn.begin(), tn.end());
        std::printf("prefill n=%d sparse_attn_batch bad_o=%d bad_smax=%d bad_ssum=%d nondet=%d ref_med_ms=%.1f lib_med_ms=%.1f ratio=%.2f\n",
                    n_q, bad_o, bad_m, bad_s, nondet, tr[tr.size() / 2] / 1000.0,
                    tn[tn.size() / 2] / 1000.0,
                    tr[tr.size() / 2] / (tn[tn.size() / 2] + 1e-9));
    }
    return 0;
}
