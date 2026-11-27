// diag_embed.cpp -- 检查 embedding 输出的量级
//
// 逐层诊断显示 L00 的残差 norm 是 14.5（dim=5120）。
// 如果 embedding 每个分量是 N(0, s^2)，norm 应该约 s*sqrt(5120) = s*71.6。
// norm=14.5 -> s ≈ 0.20。
//
// 本工具打印 embedding 的原始统计，用于判断：
//   - 模型本来就这么小（量化损失？）
//   - 还是应该乘一个 scale（如 sqrt(dim) 或 embedding_scale）
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // 找 embedding 张量
    const char* names[] = {"token_embd.weight", "output.weight",
                           "output_norm.weight"};
    for (const char* nm : names) {
        dsv41::QuantWeight w;
        if (!dsv41::weight_by_name(loader, nm, &w)) {
            std::printf("%-24s 取不到\n", nm);
            continue;
        }
        std::printf("%-24s n_in=%lld n_out=%lld type=%d\n", nm,
                    (long long)w.n_in, (long long)w.n_out, w.type_id);

        if (nm == std::string("output_norm.weight")) {
            // 一维：直接打印统计
            std::vector<float> v(static_cast<size_t>(w.n_in), 0.0f);
            if (dsv41::dequant_row(w, 0, v.data())) {
                double ss = 0.0, mn = 1e30, mx = -1e30;
                for (float x : v) {
                    ss += static_cast<double>(x) * x;
                    if (x < mn) mn = x;
                    if (x > mx) mx = x;
                }
                std::printf("  rms=%.6f  min=%.6f  max=%.6f\n",
                            std::sqrt(ss / w.n_in), mn, mx);
            }
            std::printf("\n");
            continue;
        }

        // 二维：检查前几个 token 的行
        std::vector<float> row(static_cast<size_t>(w.n_in), 0.0f);
        double all_ss = 0.0;
        int64_t cnt = 0;
        for (int64_t t = 0; t < 8 && t < w.n_out; ++t) {
            if (!dsv41::dequant_row(w, t, row.data())) break;
            double ss = 0.0, mx = 0.0;
            for (int64_t i = 0; i < w.n_in; ++i) {
                const double v = row[static_cast<size_t>(i)];
                ss += v * v;
                if (std::fabs(v) > mx) mx = std::fabs(v);
            }
            all_ss += ss;
            cnt += w.n_in;
            std::printf("  token %lld: rms=%.6f max=%.6f\n", (long long)t,
                        std::sqrt(ss / w.n_in), mx);
        }
        if (cnt > 0) {
            const double rms = std::sqrt(all_ss / cnt);
            std::printf("  平均 rms = %.6f\n", rms);
            std::printf("  若每维独立同分布，norm 应约 %.3f\n",
                        rms * std::sqrt(static_cast<double>(w.n_in)));
        }
        std::printf("\n");
    }

    // 打印相关元数据
    std::printf("=== 相关元数据 ===\n");
    const char* keys[] = {"deepseek41.embed_scale",
                          "deepseek41.embedding_scale",
                          "deepseek41.norm_eps",
                          "deepseek41.hidden_size",
                          "deepseek41.logit_scale"};
    for (const char* k : keys) {
        if (loader.has_meta(k)) {
            std::printf("  %-32s = %lld\n", k, (long long)loader.meta_int(k, -999));
        }
    }
    return 0;
}
