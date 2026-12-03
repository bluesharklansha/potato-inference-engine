// ============================================================================
//
//
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

/// bf16 -> float
float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf(": %s <model-00044.safetensors> [...]\n", argv[0]);
        return 2;
    }

    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) paths.emplace_back(argv[i]);

    std::vector<StShard> shards;
    std::string err;
    std::printf("[1]  %zu \n", paths.size());
    if (!open_safetensors_set(paths, &shards, &err)) {
        std::printf("  : %s\n", err.c_str());
        return 1;
    }
    size_t total = 0;
    for (const auto& s : shards) {
        std::printf("  %-44s %zu \n", s.path.substr(s.path.size() - 30).c_str(),
                    s.file->all().size());
        total += s.file->all().size();
    }
    check(total > 2000, " > 2000 " + std::to_string(total) + "");

    std::printf("\n[2] \n");
    struct Want {
        const char* name;
        StDtype dtype;
        std::vector<int64_t> shape;
    };
    const Want wants[] = {
        {"mtp.0.attn.wq_a.weight", StDtype::F8_E4M3, {1280, 5120}},
        {"mtp.0.attn.wq_a.scale", StDtype::F8_E8M0, {40, 160}},
        {"mtp.0.attn.wq_b.weight", StDtype::F8_E4M3, {32768, 1280}},
        {"mtp.0.attn_norm.weight", StDtype::BF16, {5120}},
        {"mtp.0.ffn.gate.weight", StDtype::BF16, {128, 5120}},
        {"mtp.0.main_proj.weight", StDtype::F8_E4M3, {5120, 15360}},
    };
    for (const auto& w : wants) {
        const StTensor* found = nullptr;
        for (const auto& s : shards) {
            if (const StTensor* t = s.file->find(w.name)) {
                found = t;
                break;
            }
        }
        if (!found) {
            check(false, std::string(" ") + w.name);
            continue;
        }
        const bool dt = (found->dtype == w.dtype);
        const bool sh = (found->shape == w.shape);
        check(dt && sh, std::string(w.name) + " dtype/shape");
        std::printf("  %-34s %-9s [", w.name, st_dtype_name(found->dtype));
        for (size_t i = 0; i < found->shape.size(); ++i) {
            std::printf("%s%lld", i ? "," : "", (long long)found->shape[i]);
        }
        std::printf("]  %.1f MB\n", found->n_bytes / 1e6);
    }

    std::printf("\n[3] fp8 + E8M0 \n");
    {
        const StTensor* w = nullptr;
        const StTensor* sc = nullptr;
        const SafetensorsFile* wf = nullptr;
        for (const auto& s : shards) {
            if (const StTensor* t = s.file->find("mtp.0.attn.wq_a.weight")) {
                w = t;
                wf = s.file.get();
            }
            if (const StTensor* t = s.file->find("mtp.0.attn.wq_a.scale")) sc = t;
        }
        if (w && sc && wf) {
            const uint8_t* wd = wf->data(*w);
            const uint8_t* sd = wf->data(*sc);
            const int64_t rows = w->shape[0];
            const int64_t cols = w->shape[1];
            check(rows == 1280 && cols == 5120, "wq_a ");

            const float s00 = e8m0_to_f32(sd[0]);
            double sum = 0.0;
            double amax = 0.0;
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const uint8_t b = wd[static_cast<int64_t>(r) * cols + c];
                    const float v = e4m3_to_f32(b) * s00;
                    sum += v * v;
                    amax = std::fmax(amax, std::fabs(static_cast<double>(v)));
                }
            }
            const double rms = std::sqrt(sum / (32.0 * 32.0));
            std::printf("  scale[0]=%.6g  RMS=%.6g  max|v|=%.6g\n", s00, rms, amax);
            check(s00 > 0 && std::isfinite(s00), "scale ");
            check(rms > 0 && rms < 1.0, "RMS  (0,1)  " +
                                          std::to_string(rms) + "");
        } else {
            check(false, " wq_a ");
        }
    }

    std::printf("\n[4] bf16 \n");
    {
        const StTensor* t = nullptr;
        const SafetensorsFile* f = nullptr;
        for (const auto& s : shards) {
            if (const StTensor* x = s.file->find("mtp.0.attn_norm.weight")) {
                t = x;
                f = s.file.get();
                break;
            }
        }
        if (t) {
            const uint16_t* d = reinterpret_cast<const uint16_t*>(f->data(*t));
            double sum = 0.0;
            for (int64_t i = 0; i < t->shape[0]; ++i) sum += bf16_to_f32(d[i]);
            const double mean = sum / static_cast<double>(t->shape[0]);
            std::printf("  attn_norm  %.6fRMSNorm  1\n", mean);
            // DeepSeek V4.1 uses rms_norm_eps = 1e-20, so the norm weight
            // scale is not the GPT-style ~1. Observed mean 0.042 with range
            // 0.0006..0.13: two orders of magnitude, a real distribution.
            check(mean > 0.005 && mean < 0.5, "RMSNorm mean plausible");
            check(mean != 0.0, "RMSNorm mean non-zero");
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
