// diag_attn_sink.cpp -- 打印 attn_sinks 的真实数值
//
// 官方 model.py:640：self.attn_sink = nn.Parameter(torch.empty(n_local_heads))
// 训练后的值应该是小幅波动的向量。
//
// 如果加载后全是 0、或同值、或量级异常（|x| > 50），
// 会让 softmax 分母 sum_exp += exp(sink - max) 系统性偏离，
// 输出被过度压缩或放大 —— 这正是「attention 置零反而更好」的典型表现。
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

    std::string tensor = "attn_sinks.weight";
    std::vector<std::string> real_shards;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else {
            real_shards.push_back(a);
        }
    }

    for (int32_t layer : {0, 1, 2, 5, 10, 19, 20, 21, 39}) {
        const std::string nm =
            "blk." + std::to_string(layer) + "." + tensor;
        dsv41::QuantWeight w;
        if (!dsv41::weight_by_name(loader, nm, &w)) {
            std::printf("%s 取不到\n", nm.c_str());
            continue;
        }
        std::printf("=== %s ===\n", nm.c_str());
        std::printf("  n_in=%lld n_out=%lld type=%d\n", (long long)w.n_in,
                    (long long)w.n_out, w.type_id);

        // 逐行反量化。原实现只解第 0 行却遍历全部 n_in*n_out，
        // 导致 non-zero 统计严重偏低（只有第 0 行是真值，其余是未初始化的 0）。
        // 这是 Engram Agent 之前踩过的同一个坑。
        std::vector<float> v(static_cast<size_t>(w.n_in * w.n_out), 0.0f);
        bool ok_all = true;
        for (int64_t r = 0; r < w.n_out; ++r) {
            if (!dsv41::dequant_row(w, r, v.data() + r * w.n_in)) {
                std::printf("  反量化第 %lld 行失败\n", (long long)r);
                ok_all = false;
                break;
            }
        }
        if (!ok_all) continue;
        const int64_t n = w.n_in * w.n_out;
        double ss = 0.0, mn = 1e30, mx = -1e30;
        int64_t nz = 0, nan = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double x = v[static_cast<size_t>(i)];
            if (!std::isfinite(x)) {
                ++nan;
                continue;
            }
            if (x != 0.0) ++nz;
            ss += x * x;
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        std::printf("  n=%lld  rms=%.6f  min=%.6f  max=%.6f  non-zero=%lld  nan=%lld\n",
                    (long long)n, std::sqrt(ss / n), mn, mx, (long long)nz,
                    (long long)nan);
        std::printf("  前 16 个: ");
        for (int64_t i = 0; i < 16 && i < n; ++i) {
            std::printf("%.4f ", v[static_cast<size_t>(i)]);
        }
        std::printf("\n");

        // 判据
        if (nz == 0) {
            std::printf("  !! 全零 —— 加载错或张量本身为 0\n");
        } else if (std::fabs(mx - mn) < 1e-9) {
            std::printf("  !! 全同值 —— 异常\n");
        } else if (mx > 50.0 || mn < -50.0) {
            std::printf("  !! 量级异常（|x|>50）—— 会让 softmax 分母偏离\n");
        } else {
            std::printf("  量级正常\n");
        }
        std::printf("\n");
    }
    return 0;
}
