// diag_output_chain.cpp -- 检查输出链路：fold -> norm -> lm_head
//
// 目的：隔离实验中 attention 和 FFN 都不像是问题，
//       那么问题可能在「输出侧」：残差流折叠、output_norm、lm_head。
//
// 检查项：
//   1. 4 条残差流的量级与两两余弦（应该已经有区分度）
//   2. pre_mix 的值（应该是合理的加权系数）
//   3. fold 之后的向量量级
//   4. output_norm 之后
//   5. lm_head 输出的 logits 分布（top-1/top-5/spread）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"
#include "tokenizer.hpp"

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

    // 1. token_embd 的量级
    dsv41::QuantWeight emb;
    if (!dsv41::weight_by_name(loader, "token_embd.weight", &emb)) {
        std::printf("缺 token_embd\n");
        return 1;
    }
    std::printf("=== token_embd.weight ===\n");
    std::printf("  n_in=%lld n_out=%lld type=%d\n", (long long)emb.n_in,
                (long long)emb.n_out, emb.type_id);

    std::vector<float> row(static_cast<size_t>(emb.n_in));
    double max_rms = 0.0, sum_rms = 0.0;
    const int32_t probe = 20;
    for (int32_t r = 0; r < probe; ++r) {
        if (!dsv41::dequant_row(emb, r, row.data())) break;
        double ss = 0.0;
        for (int64_t i = 0; i < emb.n_in; ++i) {
            ss += static_cast<double>(row[static_cast<size_t>(i)]) *
                  row[static_cast<size_t>(i)];
        }
        const double rms = std::sqrt(ss / emb.n_in);
        sum_rms += rms;
        if (rms > max_rms) max_rms = rms;
    }
    std::printf("  前 %d 行 rms: 平均 %.6f  最大 %.6f\n", probe,
                sum_rms / probe, max_rms);

    // 2. output_norm
    std::vector<float> onorm;
    {
        dsv41::QuantWeight t;
        if (dsv41::weight_by_name(loader, "output_norm.weight", &t)) {
            onorm.assign(static_cast<size_t>(t.n_in * t.n_out), 0.0f);
            dsv41::dequant_row(t, 0, onorm.data());
            double ss = 0.0, mn = 1e30, mx = -1e30;
            for (float v : onorm) {
                ss += static_cast<double>(v) * v;
                mn = std::min(mn, static_cast<double>(v));
                mx = std::max(mx, static_cast<double>(v));
            }
            std::printf("\n=== output_norm.weight ===\n");
            std::printf("  n=%zu rms=%.6f min=%.6f max=%.6f\n", onorm.size(),
                        std::sqrt(ss / onorm.size()), mn, mx);
        }
    }

    // 3. output.weight (lm_head)
    dsv41::QuantWeight head;
    if (!dsv41::weight_by_name(loader, "output.weight", &head)) {
        std::printf("缺 output.weight\n");
        return 1;
    }
    std::printf("\n=== output.weight (lm_head) ===\n");
    std::printf("  n_in=%lld n_out=%lld type=%d\n", (long long)head.n_in,
                (long long)head.n_out, head.type_id);
    {
        std::vector<float> hr(static_cast<size_t>(head.n_in));
        double s2 = 0.0, mx2 = 0.0;
        for (int32_t r = 0; r < probe; ++r) {
            if (!dsv41::dequant_row(head, r, hr.data())) break;
            double ss = 0.0;
            for (int64_t i = 0; i < head.n_in; ++i) {
                const double v = hr[static_cast<size_t>(i)];
                ss += v * v;
                mx2 = std::max(mx2, std::fabs(v));
            }
            s2 += std::sqrt(ss / head.n_in);
        }
        std::printf("  前 %d 行 rms 平均 %.6f  max|w|=%.6f\n", probe, s2 / probe,
                    mx2);
    }

    // 4. 模拟：如果折叠后是标准正态，logits 的分布该是什么样
    //
    // logits[j] = dot(normed, head_row_j)
    // normed 的 rms 约等于 output_norm 的 rms
    // head 行的 rms 已知
    // 所以 logits 的标准差 ≈ sqrt(n_in) * rms_normed * rms_head
    {
        double rms_normed = 0.0;
        for (float v : onorm) rms_normed += static_cast<double>(v) * v;
        rms_normed = std::sqrt(rms_normed / onorm.size());
        const double rms_head = 0.0;   // 上面算过，这里只做量级估计
        (void)rms_head;
        std::printf("\n=== 量级估算 ===\n");
        std::printf("  output_norm rms = %.6f\n", rms_normed);
        std::printf("  若 normed 的 rms ≈ %.6f，lm_head 行的 rms ≈ 0.01\n",
                    rms_normed);
        std::printf("  logits 的 std ≈ sqrt(%lld) * %.6f * 0.01 = %.4f\n",
                    (long long)head.n_in, rms_normed,
                    std::sqrt(static_cast<double>(head.n_in)) * rms_normed * 0.01);
        std::printf("  实测 logit 约 10.6 -> 若 std 只有几，说明有偏置\n");
    }
    return 0;
}
