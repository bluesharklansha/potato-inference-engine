// ============================================================================
// prefill.cpp
// ============================================================================
#include "prefill.hpp"

#include <cmath>
#include <cstring>

#include "dequant.hpp"
#include "ops.hpp"

namespace dsv41 {

bool matmul_quant(const QuantWeight& w, const float* x, int32_t B, float* y,
                  std::vector<float>* scratch) {
    if (!w.valid() || !x || !y || !scratch || B <= 0) return false;
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    if (n_in <= 0 || !dequant_compatible(w.type_id, n_in)) return false;

    scratch->resize(static_cast<size_t>(n_in));

    // 外层按输出行，内层对 B 个 token 累加 —— 权重只解压一次
    for (int32_t o = 0; o < n_out; ++o) {
        if (!dequant_row(w, o, scratch->data())) return false;
        const float* row = scratch->data();

        for (int32_t b = 0; b < B; ++b) {
            const float* xb = x + static_cast<int64_t>(b) * n_in;
            float acc = 0.0f;
            for (int32_t i = 0; i < n_in; ++i) {
                acc += static_cast<float>(row[i]) *
                       static_cast<float>(xb[i]);
            }
            y[static_cast<int64_t>(b) * n_out + o] = static_cast<float>(acc);
        }
    }
    return true;
}

void rms_norm_batch(const float* x, const float* weight, float* y, int32_t B,
                    int32_t n, float eps) {
    for (int32_t b = 0; b < B; ++b) {
        const float* xb = x + static_cast<int64_t>(b) * n;
        float* yb = y + static_cast<int64_t>(b) * n;
        rms_norm(xb, weight, yb, n, eps);
    }
}

void swiglu_batch(const float* gate, const float* up, float* y, int32_t total,
                  float limit) {
    swiglu(gate, up, y, total, limit);
}

void axpy_batch(float* acc, const float* v, float scale, int32_t total) {
    for (int32_t i = 0; i < total; ++i) {
        acc[i] += scale * v[i];
    }
}

}  // namespace dsv41
