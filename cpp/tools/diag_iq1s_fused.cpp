// diag_iq1s_fused.cpp -- 验证 IQ1_S 融合 GEMV
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

namespace dsv41 {
bool iq1s_matvec_fused(const QuantWeight& w, const float* x, float* y,
                       int32_t prefetch_blocks);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    int32_t repeat = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repeat" && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // 找第一个 IQ1_S 的专家张量
    const dsv41::TensorRef* t = nullptr;
    for (const auto& tt : loader.all_tensors()) {
        if (tt.name.find("ffn_gate_exps") != std::string::npos &&
            static_cast<int32_t>(tt.type) == 19) {
            t = &tt;
            break;
        }
    }
    if (!t) {
        std::printf("没找到 IQ1_S 专家张量\n");
        return 1;
    }

    dsv41::QuantWeight w;
    if (!dsv41::make_weight(loader, *t, &w, 0)) {
        std::printf("取专家失败\n");
        return 1;
    }
    std::printf("=== %s ===\n", t->name.c_str());
    std::printf("  n_in=%lld n_out=%lld type=%d\n", (long long)w.n_in,
                (long long)w.n_out, w.type_id);

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);

    std::vector<float> x(static_cast<size_t>(n_in));
    for (int32_t i = 0; i < n_in; ++i) {
        x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.017f) * 0.5f;
    }

    std::vector<float> y_ref(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> y_new(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> scratch;

    dsv41::QuantWeight wc = w;
    wc.gpu = nullptr;

    // 参考
    double ref_ms = 1e30;
    for (int32_t r = 0; r < repeat; ++r) {
        auto t0 = Clock::now();
        if (!dsv41::matvec_quant(wc, x.data(), y_ref.data(), &scratch)) {
            std::printf("参考失败\n");
            return 1;
        }
        const double ms = ms_since(t0);
        if (ms < ref_ms) ref_ms = ms;
    }

    // 融合
    double new_ms = 1e30;
    for (int32_t r = 0; r < repeat; ++r) {
        auto t0 = Clock::now();
        if (!dsv41::iq1s_matvec_fused(w, x.data(), y_new.data(), 8)) {
            std::printf("融合失败（类型或参数）\n");
            return 1;
        }
        const double ms = ms_since(t0);
        if (ms < new_ms) new_ms = ms;
    }

    double max_abs = 0.0, max_rel = 0.0, sq_ref = 0.0, sq_diff = 0.0;
    int32_t n_bad = 0;
    for (int32_t o = 0; o < n_out; ++o) {
        const double a = y_ref[static_cast<size_t>(o)];
        const double b = y_new[static_cast<size_t>(o)];
        sq_ref += a * a;
        const double d = std::fabs(a - b);
        sq_diff += d * d;
        if (d > max_abs) max_abs = d;
        if (std::fabs(a) > 1e-9) {
            const double r = d / std::fabs(a);
            if (r > max_rel) max_rel = r;
        }
        if (d > 1e-4) ++n_bad;
    }

    std::printf("\n相对 L2 误差 = %.3e\n", std::sqrt(sq_diff / (sq_ref + 1e-30)));
    std::printf("最大绝对误差 = %.3e  最大相对 = %.3e\n", max_abs, max_rel);
    std::printf("超 1e-4 的元素: %d / %d\n", n_bad, n_out);
    std::printf("\n速度（%d 次取最快）:\n", repeat);
    std::printf("  现有 matvec_quant: %.2f ms\n", ref_ms);
    std::printf("  融合 iq1s_fused : %.2f ms  (%.2fx)\n", new_ms,
                ref_ms / (new_ms > 1e-9 ? new_ms : 1e-9));
    // 判定用 L2 相对误差（相对误差会被接近 0 的元素放大，不适合做单值判据）
    const double l2_rel = std::sqrt(sq_diff / (sq_ref + 1e-30));
    std::printf("\n判定: %s (L2 相对 %.2e, 超阈值元素 %d)\n",
                (l2_rel < 1e-5 && n_bad == 0) ? "数值一致" : "需检查",
                l2_rel, n_bad);
    return 0;
}
