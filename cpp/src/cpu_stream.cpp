// cpu_stream.cpp -- CPU 流式专家实现
//
// 核心思路（对应用户需求「让算和移基本重合」）：
//
//   现有路径：dequant_row 把整行反量化到 scratch  →  再读 scratch 做点积
//             每行多一次 5120 float 的写 + 读（= 40 KiB 冗余流量/行）
//
//   新路径：  按块（256 元素 = 一个量化块）反量化到栈上的小块，
//             立刻乘累加进累加器，然后预取下一块
//
// 预取：_mm_prefetch 提前 8 个块（8 x 256 x 4B = 8 KiB）拉进 L1/L2，
//       等真正用到时已经在缓存里。
#include "cpu_stream.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "dequant.hpp"
// simd.hpp 必须在 dequant.hpp 之后包含：本文件原来没有包含任何定义
// DSV41_HAVE_AVX2 的头，导致下面通用路径里的 AVX2/FMA 与 _mm_prefetch
// 全是编译期死代码 —— 实际跑的是纯标量循环。
// 证据：dumpbin /disasm cpu_stream.cpp.obj（/arch:AVX2 编）里
//       vfmadd 0 条、prefetch 0 条、mulss/addss 14 条。
// 注意：融合 kernel（cpu_stream_iq2.cpp / cpu_stream_iq1s.cpp）用的是
// #if defined(__AVX2__)，不受这里影响，数值也不变。
#include "simd.hpp"

#ifdef DSV41_HAVE_AVX2
#include <immintrin.h>
#endif

namespace dsv41 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

// 注意：dequant.hpp 已经有同名的全局 block_elems_of，
// 这里改名避免重载歧义。
int32_t cs_block_elems(int32_t tid) {
    switch (tid) {
        case 0:  return 1;      // F32
        case 30: return 1;      // BF16
        case 8:  return 32;     // Q8_0
        case 20: return 32;     // IQ4_NL
        case 39: return 32;     // MXFP4
        case 42: return 64;     // Q2_0
        case 16:
        case 17:
        case 18:
        case 19:
        case 21:
        case 22:
        case 23:
        case 13:
        case 14:
            return 256;
        default: return 0;
    }
}

/// 按类型反量化一个块（最多 256 个元素）
int32_t dequant_block(int32_t tid, const void* src, float* dst) {
    switch (tid) {
        case 0:
            std::memcpy(dst, src, 4 * 8);   // 占位，F32 走直接路径
            return 8;
        case 30:
            dequant_bf16(static_cast<const uint16_t*>(src), dst, 8);
            return 8;
        case 8:  dequant_q8_0(static_cast<const BlockQ8_0*>(src), dst, 32); return 32;
        case 20: dequant_iq4_nl(static_cast<const BlockIQ4NL*>(src), dst, 32); return 32;
        case 39: dequant_mxfp4(static_cast<const BlockMXFP4*>(src), dst, 32); return 32;
        case 42: dequant_q2_0(static_cast<const BlockQ2_0*>(src), dst, 64); return 64;
        case 13: dequant_q5_k(static_cast<const BlockQ5_K*>(src), dst, 256); return 256;
        case 14: dequant_q6_k(static_cast<const BlockQ6_K*>(src), dst, 256); return 256;
        case 16: dequant_iq2_xxs(static_cast<const BlockIQ2_XXS*>(src), dst, 256); return 256;
        case 17: dequant_iq2_xs(static_cast<const BlockIQ2_XS*>(src), dst, 256); return 256;
        case 18: dequant_iq3_xxs(static_cast<const BlockIQ3XXS*>(src), dst, 256); return 256;
        case 19: dequant_iq1_s(static_cast<const BlockIQ1S*>(src), dst, 256); return 256;
        case 21: dequant_iq3_s(static_cast<const BlockIQ3S*>(src), dst, 256); return 256;
        case 22: dequant_iq2_s(static_cast<const BlockIQ2S*>(src), dst, 256); return 256;
        case 23: dequant_iq4_xs(static_cast<const BlockIQ4XS*>(src), dst, 256); return 256;
        default: return 0;
    }
}

/// 块的字面字节数
int32_t block_bytes_of(int32_t tid) {
    switch (tid) {
        case 0:  return 4;
        case 30: return 2;
        case 8:  return 34;
        case 20: return 18;
        case 39: return 17;
        case 42: return 18;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 19: return 50;
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        default: return 0;
    }
}

/// AVX2 水平求和
#ifdef DSV41_HAVE_AVX2
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}
#endif

}  // namespace

CpuStreamStats& cpu_stream_stats() {
    static CpuStreamStats s;
    return s;
}

bool cpu_stream_matvec(const QuantWeight& w, const float* x, float* y,
                       std::vector<float>* scratch,
                       const CpuStreamConfig& cfg) {
    if (!w.valid() || x == nullptr || y == nullptr) return false;

    const auto t0 = Clock::now();

    // IQ1_S 走专用融合 kernel（实测快 5.33 倍）
    //
    // UD-IQ1-S 的专家权重几乎全是 IQ1_S（每层 3 个 884 MB 张量），
    // 所以这条快速路径覆盖了绝大部分计算量。
    if (w.type_id == 19 && cfg.use_avx2) {
        if (iq1s_matvec_fused(w, x, y, cfg.prefetch_dist)) {
            auto& st = cpu_stream_stats();
            st.bytes_read += w.total_bytes();
            st.ms += ms_since(t0);
            ++st.experts;
            return true;
        }
        // 失败则落到通用路径
    }

    // IQ2_XS / IQ2_S / IQ3_XXS / IQ2_XXS 也走专用融合 kernel。
    //
    // 这四种加起来是本模型**全部** 120 个专家张量（16: 76 个、17: 27 个、
    // 22: 16 个、18: 1 个），原本全落通用路径（每块 dequant 到 buf 再读回，
    // 实测 2304x5120 要 22~25 ms）。融合后同样不落中间缓冲。
    if (cfg.use_avx2) {
        bool fused = false;
        switch (w.type_id) {
            case 17:
                fused = iq2xs_matvec_fused(w, x, y, cfg.prefetch_dist);
                break;
            case 22:
                fused = iq2s_matvec_fused(w, x, y, cfg.prefetch_dist);
                break;
            case 18:
                fused = iq3xxs_matvec_fused(w, x, y, cfg.prefetch_dist);
                break;
            case 16:
                fused = iq2xxs_matvec_fused(w, x, y, cfg.prefetch_dist);
                break;
            default:
                break;
        }
        if (fused) {
            auto& st = cpu_stream_stats();
            st.bytes_read += w.total_bytes();
            st.ms += ms_since(t0);
            ++st.experts;
            return true;
        }
        // 失败则落到通用路径
    }

    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    const int32_t be = cs_block_elems(w.type_id);
    const int32_t bb = block_bytes_of(w.type_id);
    if (be <= 0 || bb <= 0) {
        // 不支持的类型，回退到原来的逐行路径
        if (scratch == nullptr) return false;
        scratch->resize(static_cast<size_t>(n_in));
        for (int32_t o = 0; o < n_out; ++o) {
            if (!dequant_row(w, o, scratch->data())) return false;
            double acc = 0.0;
            for (int32_t i = 0; i < n_in; ++i) {
                acc += static_cast<double>((*scratch)[static_cast<size_t>(i)]) * x[i];
            }
            y[o] = static_cast<float>(acc);
        }
        return true;
    }

    const int32_t nblk = n_in / be;
    const int64_t row_bytes = static_cast<int64_t>(nblk) * bb;

    // 栈上的块缓冲（最大 256 个 float = 1 KiB）
    alignas(32) float buf[256];

    for (int32_t o = 0; o < n_out; ++o) {
        const uint8_t* row = w.data + static_cast<int64_t>(o) * row_bytes;

        // ---- 预取：把后面 prefetch_dist 个块拉进缓存 ----
        //
        // 每块 bb 字节，预取距离按「块数」算。
        // _mm_prefetch 的 T0 提示是「即将用到，放进 L1」。
        for (int32_t k = 0; k < std::min(cfg.prefetch_dist, nblk); ++k) {
#ifdef DSV41_HAVE_AVX2
            _mm_prefetch(reinterpret_cast<const char*>(row + k * bb), _MM_HINT_T0);
#endif
        }

        float acc_total = 0.0f;
#ifdef DSV41_HAVE_AVX2
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
#endif
        float acc_tail = 0.0f;

        for (int32_t b = 0; b < nblk; ++b) {
            // 预取更远的块
            const int32_t pf = b + cfg.prefetch_dist;
            if (pf < nblk) {
#ifdef DSV41_HAVE_AVX2
                _mm_prefetch(reinterpret_cast<const char*>(row + pf * bb),
                             _MM_HINT_T0);
#endif
            }

            const int32_t got = dequant_block(w.type_id, row + b * bb, buf);
            if (got <= 0) return false;

            const float* xb = x + static_cast<int64_t>(b) * be;

#ifdef DSV41_HAVE_AVX2
            int32_t i = 0;
            for (; i + 16 <= got; i += 16) {
                const __m256 r0 = _mm256_load_ps(buf + i);
                const __m256 r1 = _mm256_load_ps(buf + i + 8);
                const __m256 x0 = _mm256_loadu_ps(xb + i);
                const __m256 x1 = _mm256_loadu_ps(xb + i + 8);
                acc0 = _mm256_fmadd_ps(r0, x0, acc0);
                acc1 = _mm256_fmadd_ps(r1, x1, acc1);
            }
            for (; i < got; ++i) acc_tail += buf[i] * xb[i];
#else
            for (int32_t i = 0; i < got; ++i) acc_tail += buf[i] * xb[i];
#endif
        }

#ifdef DSV41_HAVE_AVX2
        acc0 = _mm256_add_ps(acc0, acc1);
        acc_total = hsum256(acc0) + acc_tail;
#else
        acc_total = acc_tail;
#endif
        y[o] = acc_total;
    }

    auto& st = cpu_stream_stats();
    st.bytes_read += static_cast<int64_t>(n_out) * row_bytes;
    st.ms += ms_since(t0);
    ++st.experts;
    return true;
}

bool cpu_stream_expert(const QuantWeight& gate, const QuantWeight& up,
                       const QuantWeight& down, int32_t expert, int32_t n_experts,
                       const float* x, float* out, int32_t dim, int32_t inter,
                       float limit, std::vector<float>* scratch,
                       const CpuStreamConfig& cfg) {
    if (n_experts <= 0 || expert < 0 || expert >= n_experts) return false;

    // 切出本专家的三个张量视图
    const int64_t rpe_g = gate.n_out / n_experts;
    const int64_t rpe_u = up.n_out / n_experts;
    const int64_t rpe_d = down.n_out / n_experts;
    const int64_t rb_g = gate.row_bytes();
    const int64_t rb_u = up.row_bytes();
    const int64_t rb_d = down.row_bytes();

    QuantWeight g = gate;
    g.data = gate.data + static_cast<int64_t>(expert) * rpe_g * rb_g;
    g.n_out = rpe_g;
    QuantWeight u = up;
    u.data = up.data + static_cast<int64_t>(expert) * rpe_u * rb_u;
    u.n_out = rpe_u;
    QuantWeight d = down;
    d.data = down.data + static_cast<int64_t>(expert) * rpe_d * rb_d;
    d.n_out = rpe_d;

    if (scratch == nullptr) return false;
    if (scratch->size() < static_cast<size_t>(std::max(inter, dim))) {
        scratch->resize(static_cast<size_t>(std::max(inter, dim)));
    }

    // gate 和 up 的输出都是 inter 维
    std::vector<float> h_gate(static_cast<size_t>(inter));
    std::vector<float> h_up(static_cast<size_t>(inter));

    if (!cpu_stream_matvec(g, x, h_gate.data(), scratch, cfg)) return false;
    if (!cpu_stream_matvec(u, x, h_up.data(), scratch, cfg)) return false;

    // SwiGLU（官方 model.py:847-850）
    //   up   = clamp(up, -limit, +limit)
    //   gate = clamp(gate, max=limit)
    //   x = silu(gate) * up
    for (int32_t i = 0; i < inter; ++i) {
        float gg = h_gate[static_cast<size_t>(i)];
        float uu = h_up[static_cast<size_t>(i)];
        if (limit > 0.0f) {
            if (gg > limit) gg = limit;
            if (uu > limit) uu = limit;
            if (uu < -limit) uu = -limit;
        }
        const float silu = gg / (1.0f + std::exp(-gg));
        h_gate[static_cast<size_t>(i)] = silu * uu;
    }

    return cpu_stream_matvec(d, h_gate.data(), out, scratch, cfg);
}

}  // namespace dsv41
