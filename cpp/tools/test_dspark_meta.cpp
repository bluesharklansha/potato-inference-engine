// ============================================================================
//
//
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "dspark_meta.hpp"
#include "fp8.hpp"
#include "safetensors.hpp"

using namespace dsv41;

namespace {
int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf(": %s <mtp shard>...\n", argv[0]);
        return 2;
    }
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) paths.emplace_back(argv[i]);

    DsparkWeights w;
    DsparkConfig cfg;
    std::string err;
    std::printf("[1]  DSpark \n");
    if (!w.open(paths, cfg, &err)) {
        std::printf("  : %s\n", err.c_str());
        return 1;
    }
    std::printf("%s", w.describe().c_str());

    check(w.ready(), "ready");
    check(w.layers().size() == 3, " 3  " +
                                      std::to_string(w.layers().size()) + "");

    std::printf("\n[2] \n");
    for (size_t l = 0; l < w.layers().size(); ++l) {
        const auto& r = w.layers()[l];
        const std::string tag = "mtp." + std::to_string(l);

        check(r.attn_sink && r.q_norm && r.kv_norm, tag + " attn norm/sink");
        check(r.wq_a && r.wq_a_scale, tag + " wq_a");
        check(r.wq_b && r.wq_b_scale, tag + " wq_b");
        check(r.wkv && r.wkv_scale, tag + " wkv");
        check(r.wo_a && r.wo_a_scale, tag + " wo_a");
        check(r.wo_b && r.wo_b_scale, tag + " wo_b");
        check(r.attn_norm && r.ffn_norm, tag + " norms");
        check(r.gate && r.gate_bias, tag + " moe gate");
        check(r.shared_w1 && r.shared_w2 && r.shared_w3, tag + " shared");
        check(r.hc_attn_base && r.hc_ffn_base, tag + " hc_*");

        int32_t n_exp = 0;
        for (const auto& e : r.experts) {
            if (e.w1 && e.w1_scale && e.w2 && e.w2_scale && e.w3 &&
                e.w3_scale) {
                ++n_exp;
            }
        }
        check(n_exp == 128, tag + "  128  " +
                                std::to_string(n_exp) + "");
    }

    std::printf("\n[3] stage \n");
    const auto& l0 = w.layers()[0];
    const auto& l2 = w.layers()[2];
    check(l0.main_proj && l0.main_proj_scale && l0.main_norm,
          "mtp.0  main_proj + main_norm");
    check(!l2.main_proj, "mtp.2  main_proj");
    check(l2.norm && l2.markov_embed && l2.markov_head && l2.confidence_proj,
          "mtp.2  norm + markov_head + confidence_head");
    check(!l0.markov_head, "mtp.0  markov_head");

    std::printf("\n[4] \n");
    {
        const uint8_t* wd = w.ptr(l0.main_proj);
        const uint8_t* sd = w.ptr(l0.main_proj_scale);
        if (wd && sd) {
            const int64_t cols = l0.main_proj->shape[1];   // 15360
            const float s = e8m0_to_f32(sd[0]);
            double sum = 0.0;
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const uint8_t b = wd[r * cols + c];
                    const double v = static_cast<double>(e4m3_to_f32(b)) * s;
                    sum += v * v;
                }
            }
            const double rms = std::sqrt(sum / 1024.0);
            std::printf("  main_proj scale=%.6g RMS=%.6g\n", s, rms);
            check(s > 0 && std::isfinite(s), "main_proj scale ");
            check(rms > 1e-6 && rms < 10.0, "main_proj RMS ");
        }
    }
    {
        const uint8_t* d = w.ptr(l2.markov_embed);
        if (d) {
            const uint16_t* b = reinterpret_cast<const uint16_t*>(d);
            double amax = 0.0;
            for (int i = 0; i < 256; ++i) {
                const uint32_t bits = static_cast<uint32_t>(b[i]) << 16;
                float f;
                std::memcpy(&f, &bits, sizeof(f));
                amax = std::fmax(amax, std::fabs(static_cast<double>(f)));
            }
            std::printf("  markov_embed  256  max|v|=%.6g\n", amax);
            check(amax > 0 && amax < 100.0, "markov_embed ");
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
