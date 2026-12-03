// diag_cpu_stream.cpp -- 验证 CPU 流式专家：正确性 + 速度
//
// 对比 cpu_stream_matvec 与 matvec_quant（CPU 路径）：
//   1. 数值是否一致（应逐位或差 ~1e-6）
//   2. 速度是否更快
//
// 用真实 GGUF 的专家权重。
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cpu_stream.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int32_t probe_dim = 5120;
    int32_t layer = 0;
    int32_t reps = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dim" && i + 1 < argc) {
            probe_dim = std::atoi(argv[++i]);
        } else if (a == "--layer" && i + 1 < argc) {
            // 本模型是混合量化：blk.0 全 IQ2_XXS(16)，
            // IQ2_XS(17) 在 blk.9/12/23...，IQ2_S(22) 在 blk.8/10/17...，
            // IQ3_XXS(18) 只有 blk.23.ffn_down_exps。
            layer = std::atoi(argv[++i]);
        } else if (a == "--reps" && i + 1 < argc) {
            // 本机有后台负载（Resilio / vmware / QQ），单次测量波动可达 ±30%，
            // 取 reps 次里的 min 才稳。
            reps = std::atoi(argv[++i]);
            if (reps < 1) reps = 1;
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

    // 取指定层的一个专家做样本（默认 blk.0，用 --layer 换成别的层）
    const char* names[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                           "ffn_down_exps.weight"};
    for (const char* nm : names) {
        const std::string full =
            std::string("blk.") + std::to_string(layer) + "." + nm;
        const dsv41::TensorRef* t = loader.find(full);
        if (!t) {
            std::printf("%s 不存在\n", full.c_str());
            continue;
        }
        dsv41::QuantWeight w;
        if (!dsv41::make_weight(loader, *t, &w, 0)) {
            std::printf("%s 取专家 0 失败\n", full.c_str());
            continue;
        }
        std::printf("\n=== %s ===\n", full.c_str());
        std::printf("  n_in=%lld n_out=%lld type=%d  row_bytes=%lld\n",
                    (long long)w.n_in, (long long)w.n_out, w.type_id,
                    (long long)w.row_bytes());

        const int32_t n_in = static_cast<int32_t>(w.n_in);
        const int32_t n_out = static_cast<int32_t>(w.n_out);

        // 输入向量：固定种子，可复现
        std::vector<float> x(static_cast<size_t>(n_in));
        for (int32_t i = 0; i < n_in; ++i) {
            x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.017f) * 0.5f;
        }

        std::vector<float> y_ref(static_cast<size_t>(n_out), 0.0f);
        std::vector<float> y_new(static_cast<size_t>(n_out), 0.0f);
        std::vector<float> scratch;

        // ---- 参考：现有 matvec_quant 的 CPU 路径 ----
        // 注意 Weight 的 gpu 为空，所以强制走 CPU
        dsv41::QuantWeight wc = w;
        wc.gpu = nullptr;

        double ref_ms = 1e30;
        bool ok1 = false;
        for (int32_t r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ok1 = dsv41::matvec_quant(wc, x.data(), y_ref.data(), &scratch);
            const double ms = ms_since(t0);
            if (ms < ref_ms) ref_ms = ms;
        }

        // ---- 新：cpu_stream_matvec ----
        dsv41::CpuStreamConfig cfg;
        std::vector<float> scratch2;
        double new_ms = 1e30;
        bool ok2 = false;
        for (int32_t r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            ok2 = dsv41::cpu_stream_matvec(w, x.data(), y_new.data(),
                                           &scratch2, cfg);
            const double ms = ms_since(t0);
            if (ms < new_ms) new_ms = ms;
        }

        if (!ok1 || !ok2) {
            std::printf("  失败: ref=%d new=%d\n", (int)ok1, (int)ok2);
            continue;
        }

        // ---- 对比 ----
        double max_abs = 0.0, max_rel = 0.0;
        double sq_ref = 0.0, sq_diff = 0.0;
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
        std::printf("  相对 L2 误差 = %.3e\n", std::sqrt(sq_diff / (sq_ref + 1e-30)));
        std::printf("  最大绝对误差 = %.3e  最大相对 = %.3e\n", max_abs, max_rel);
        std::printf("  超 1e-4 的元素: %d / %d\n", n_bad, n_out);
        std::printf("  速度: 现有 %.2f ms -> 流式 %.2f ms  (%.2fx)\n",
                    ref_ms, new_ms, ref_ms / (new_ms > 1e-9 ? new_ms : 1e-9));
        std::printf("  判定: %s\n",
                    (max_rel < 1e-4) ? "一致" : "有偏差，需检查");
    }
    return 0;
}
