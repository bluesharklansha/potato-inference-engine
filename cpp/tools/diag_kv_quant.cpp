// diag_kv_quant.cpp -- 验证 KV 量化往返误差
//
// 对比三种方案：
//   I8       （int8 + fp16 scale，原来的实现）
//   E4M3     （e4m3 + UE8M0 block-32，官方 V4.1 规格）
//   F32      （无量化，基准）
//
// 用真实分布的 kv 向量测 encode -> decode 的相对误差。
//
// 判据：
//   如果 E4M3 的误差明显小于 I8，说明换对了
//   如果两者接近，说明量化不是主要问题
#include <cmath>
#include <cstdio>
#include <random>
#include <cstring>
#include <string>
#include <vector>

#include "kv_cache.hpp"
#include "fp8.hpp"
#include "ops.hpp"

using namespace dsv41;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    constexpr int32_t kHeadDim = 512;
    const dsv41::KvDtype dtypes[] = {dsv41::KvDtype::F32, dsv41::KvDtype::I8, dsv41::KvDtype::E4M3};
    const char* names[] = {"F32  ", "I8   ", "E4M3 "};

    // 三种分布的代表性 kv 向量
    struct Case {
        const char* name;
        float sd;      // 高斯标准差
        float outlier; // 是否加离群值
    };
    const Case cases[] = {
        {"rms~0.25 (kv_norm 后)", 0.25f, 0.0f},
        {"rms~1.0", 1.0f, 0.0f},
        {"rms~2.0", 2.0f, 0.0f},
        {"含离群值 (max=11.5)", 0.5f, 11.5f},
        {"小值 (rms~0.001)", 0.001f, 0.0f},
    };

    std::printf("%-24s %-8s %-14s %-14s\n", "case", "dtype", "rel_L2", "max_abs");
    std::printf("%s\n", std::string(64, '-').c_str());

    for (const auto& c : cases) {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, c.sd);
        std::vector<float> src(kHeadDim);
        for (int32_t i = 0; i < kHeadDim; ++i) src[i] = dist(rng);
        if (c.outlier != 0.0f) src[17] = c.outlier;
        if (c.outlier != 0.0f) src[200] = -c.outlier * 0.7f;

        double amp = 0.0;
        for (float v : src) amp += static_cast<double>(v) * v;
        amp = std::sqrt(amp / kHeadDim);

        for (size_t d = 0; d < 3; ++d) {
            // 用 LayerKvCache 的静态 encode/decode 不方便（它们是私有），
            // 这里直接模拟同样的算法。
            std::vector<uint8_t> buf(4096, 0);
            std::vector<float> dst(kHeadDim, 0.0f);

            if (dtypes[d] == dsv41::KvDtype::F32) {
                std::memcpy(dst.data(), src.data(), kHeadDim * sizeof(float));
            } else if (dtypes[d] == dsv41::KvDtype::I8) {
                quantize_i8_blocks(src.data(),
                                   reinterpret_cast<int8_t*>(buf.data()),
                                   kHeadDim);
                dequantize_i8_blocks(
                    reinterpret_cast<const int8_t*>(buf.data()), dst.data(),
                    kHeadDim);
            } else {
                // E4M3 + UE8M0 block-32
                for (int32_t b = 0; b < kHeadDim / 32; ++b) {
                    const float* xb = src.data() + b * 32;
                    float amax = 0.0f;
                    for (int32_t i = 0; i < 32; ++i) {
                        const float v = std::fabs(xb[i]);
                        if (v > amax) amax = v;
                    }
                    if (amax < 1e-4f) amax = 1e-4f;
                    const float s_raw = amax * (1.0f / 448.0f);
                    float sc = std::exp2(std::ceil(std::log2(s_raw)));
                    const uint8_t sb = f32_to_e8m0(sc);
                    sc = e8m0_to_f32(sb);
                    if (sc == 0.0f) sc = 1.0f;
                    const float inv = 1.0f / sc;
                    for (int32_t i = 0; i < 32; ++i) {
                        float q = xb[i] * inv;
                        if (q > 448.0f) q = 448.0f;
                        if (q < -448.0f) q = -448.0f;
                        dst[b * 32 + i] = e4m3_to_f32(f32_to_e4m3(q)) * sc;
                    }
                }
            }

            double sq_src = 0.0, sq_diff = 0.0, max_abs = 0.0;
            for (int32_t i = 0; i < kHeadDim; ++i) {
                sq_src += static_cast<double>(src[i]) * src[i];
                const double dd = std::fabs(src[i] - dst[i]);
                sq_diff += dd * dd;
                if (dd > max_abs) max_abs = dd;
            }
            std::printf("%-24s %-8s %.4e      %.4e\n", c.name, names[d],
                        std::sqrt(sq_diff / (sq_src + 1e-30)), max_abs);
        }
        std::printf("  (rms=%.4f)\n\n", amp);
    }
    return 0;
}
