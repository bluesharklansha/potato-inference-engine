// probe_ops_mhc.cpp -- mhc CPU 算子探针（同进程 ABBA + 逐位对拍）
//
// 对比库里的 compute_mixes / hc_pre / hc_post 与改动前的标量参考实现。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mhc.hpp"

using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point a) {
    return std::chrono::duration<double, std::micro>(Clock::now() - a).count();
}

namespace {

// ---- 改动前标量参考实现（逐字复制原 mhc.cpp 逻辑） ----
void ref_compute_mixes(const float* x, int32_t hc_mult, int32_t dim,
                       const float* hc_fn, float norm_eps, float* out_mixes) {
    const int32_t stream = hc_mult * dim;
    const int32_t mix_size = (2 + hc_mult) * hc_mult;
    double ss = 0.0;
    for (int32_t i = 0; i < stream; ++i) {
        ss += static_cast<float>(x[i]) * x[i];
    }
    const double mean = ss / static_cast<float>(stream);
    const float rsqrt = static_cast<float>(1.0 / std::sqrt(mean + norm_eps));
    for (int32_t o = 0; o < mix_size; ++o) {
        const float* col = hc_fn + static_cast<int64_t>(o) * stream;
        float acc = 0.0f;
        for (int32_t i = 0; i < stream; ++i) {
            acc += static_cast<float>(col[i]) * x[i];
        }
        out_mixes[o] = static_cast<float>(acc) * rsqrt;
    }
}

void ref_hc_pre(const float* x, int32_t hc_mult, int32_t dim,
                const float* pre, float* out) {
    for (int32_t d = 0; d < dim; ++d) out[d] = 0.0f;
    for (int32_t j = 0; j < hc_mult; ++j) {
        const float w = pre[j];
        const float* src = x + static_cast<int64_t>(j) * dim;
        for (int32_t d = 0; d < dim; ++d) out[d] += w * src[d];
    }
}

void ref_hc_post(const float* x, const float* residual, int32_t hc_mult,
                 int32_t dim, const float* post, const float* comb,
                 float* out) {
    for (int32_t j = 0; j < hc_mult; ++j) {
        const float pj = post[j];
        float* dst = out + static_cast<int64_t>(j) * dim;
        for (int32_t d = 0; d < dim; ++d) dst[d] = pj * x[d];
    }
    for (int32_t i = 0; i < hc_mult; ++i) {
        const float* comb_row = comb + static_cast<size_t>(i) * hc_mult;
        const float* src = residual + static_cast<int64_t>(i) * dim;
        for (int32_t j = 0; j < hc_mult; ++j) {
            const float c = comb_row[j];
            if (c == 0.0f) continue;
            float* dst = out + static_cast<int64_t>(j) * dim;
            for (int32_t d = 0; d < dim; ++d) dst[d] += c * src[d];
        }
    }
}

struct Stat {
    double med = 0, p10 = 0, p90 = 0, minv = 0, maxv = 0;
};
static Stat stats(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
        size_t idx = static_cast<size_t>(q * (v.size() - 1));
        return v[idx];
    };
    s.minv = v.front();
    s.maxv = v.back();
    s.p10 = at(0.10);
    s.p90 = at(0.90);
    s.med = at(0.50);
    return s;
}

// 简单确定性伪随机（不依赖平台随机数）
uint32_t g_seed = 0x12345678u;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    const float u = static_cast<float>(g_seed >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 60;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        }
    }
    const int32_t hc = 4;
    const int32_t dim = 5120;
    const int32_t stream = hc * dim;
    const int32_t mix_size = (2 + hc) * hc;
    const float eps = 1e-20f;
    const float hc_eps = 1e-6f;

    std::vector<float> x(static_cast<size_t>(stream));
    std::vector<float> hc_fn(static_cast<size_t>(mix_size) * stream);
    for (auto& v : x) v = rnd(-2.0f, 2.0f);
    for (auto& v : hc_fn) v = rnd(-0.05f, 0.05f);
    std::vector<float> mixes_ref(static_cast<size_t>(mix_size), 0.0f);
    std::vector<float> mixes_new(static_cast<size_t>(mix_size), 0.0f);
    ref_compute_mixes(x.data(), hc, dim, hc_fn.data(), eps, mixes_ref.data());
    dsv41::compute_mixes(x.data(), hc, dim, hc_fn.data(), eps,
                         mixes_new.data());
    const bool mix_exact =
        std::memcmp(mixes_ref.data(), mixes_new.data(),
                    static_cast<size_t>(mix_size) * sizeof(float)) == 0;
    {
        std::vector<double> tr, tn;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ref_compute_mixes(x.data(), hc, dim, hc_fn.data(), eps,
                              mixes_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::compute_mixes(x.data(), hc, dim, hc_fn.data(), eps,
                                 mixes_new.data());
            tn.push_back(us_since(t0));
            t0 = Clock::now();
            ref_compute_mixes(x.data(), hc, dim, hc_fn.data(), eps,
                              mixes_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::compute_mixes(x.data(), hc, dim, hc_fn.data(), eps,
                                 mixes_new.data());
            tn.push_back(us_since(t0));
        }
        Stat sr = stats(tr), sn = stats(tn);
        std::printf(
            "compute_mixes exact=%d ref_us med=%.1f p10=%.1f p90=%.1f | "
            "new_us med=%.1f p10=%.1f p90=%.1f | ratio=%.3f\n",
            mix_exact ? 1 : 0, sr.med, sr.p10, sr.p90, sn.med, sn.p10, sn.p90,
            sr.med / (sn.med > 1e-9 ? sn.med : 1e-9));
    }

    // ---- hc_pre / hc_post ----
    std::vector<float> pre(static_cast<size_t>(hc));
    std::vector<float> post(static_cast<size_t>(hc));
    std::vector<float> comb(static_cast<size_t>(hc * hc));
    std::vector<float> residual(static_cast<size_t>(stream));
    for (auto& v : pre) v = rnd(0.01f, 0.5f);
    for (auto& v : post) v = rnd(0.01f, 0.5f);
    for (auto& v : comb) v = rnd(0.01f, 0.3f);
    comb[3] = 0.0f;  // 覆盖 c==0 分支
    for (auto& v : residual) v = rnd(-2.0f, 2.0f);

    std::vector<float> hpre_ref(static_cast<size_t>(dim), 0.0f);
    std::vector<float> hpre_new(static_cast<size_t>(dim), 0.0f);
    ref_hc_pre(x.data(), hc, dim, pre.data(), hpre_ref.data());
    dsv41::hc_pre(x.data(), hc, dim, pre.data(), hpre_new.data());
    const bool pre_exact =
        std::memcmp(hpre_ref.data(), hpre_new.data(),
                    static_cast<size_t>(dim) * sizeof(float)) == 0;
    {
        std::vector<double> tr, tn;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ref_hc_pre(x.data(), hc, dim, pre.data(), hpre_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::hc_pre(x.data(), hc, dim, pre.data(), hpre_new.data());
            tn.push_back(us_since(t0));
        }
        Stat sr = stats(tr), sn = stats(tn);
        std::printf("hc_pre exact=%d ref_us med=%.2f | new_us med=%.2f | ratio=%.3f\n",
                    pre_exact ? 1 : 0, sr.med, sn.med,
                    sr.med / (sn.med > 1e-9 ? sn.med : 1e-9));
    }

    std::vector<float> hpost_ref(static_cast<size_t>(stream), 0.0f);
    std::vector<float> hpost_new(static_cast<size_t>(stream), 0.0f);
    ref_hc_post(x.data(), residual.data(), hc, dim, post.data(), comb.data(),
                hpost_ref.data());
    dsv41::hc_post(x.data(), residual.data(), hc, dim, post.data(), comb.data(),
                   hpost_new.data());
    const bool post_exact =
        std::memcmp(hpost_ref.data(), hpost_new.data(),
                    static_cast<size_t>(stream) * sizeof(float)) == 0;
    {
        std::vector<double> tr, tn;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ref_hc_post(x.data(), residual.data(), hc, dim, post.data(),
                        comb.data(), hpost_ref.data());
            tr.push_back(us_since(t0));
            t0 = Clock::now();
            dsv41::hc_post(x.data(), residual.data(), hc, dim, post.data(),
                           comb.data(), hpost_new.data());
            tn.push_back(us_since(t0));
        }
        Stat sr = stats(tr), sn = stats(tn);
        std::printf("hc_post exact=%d ref_us med=%.2f | new_us med=%.2f | ratio=%.3f\n",
                    post_exact ? 1 : 0, sr.med, sn.med,
                    sr.med / (sn.med > 1e-9 ? sn.med : 1e-9));
    }

    // hc_eps 未用，避免未使用警告
    (void)hc_eps;
    return 0;
}
