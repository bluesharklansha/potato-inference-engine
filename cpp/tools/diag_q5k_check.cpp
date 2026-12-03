// ============================================================================
// diag_q5k_check.cpp —— Engram 数值正确性的逐位检查
//
// 目标：查清「engram 接通后 PPL 从 156.8 掉到 650.4（4.1 倍）」是哪个
// 反量化 / 计算环节错了。
//
// 做法：把引擎的每一环与**独立手写的 llama.cpp 参考实现**逐元素对比，
// 全部读真实 GGUF 权重，不使用引擎的任何中间结果。
//
//   A. Q5_K (type 13)   : blk.1/14.engram_wkv.weight（新布局）
//                         引擎 dequant_row vs 逐行照抄 ggml dequantize_row_q5_K
//   B. Q6_K (type 14)   : blk.1.engram_kv.weight（旧布局，作为对照）
//   C. BF16 (type 30)   : blk.1/14.engram_k / engram_q.weight
//   D. IQ4_NL (type 20) : per_layer_token_embd.weight（engram 表，144 B/行）
//   E. Q5_K GPU GEMV    : gemv_q5k vs「CPU 反量化 + double 点积」
//   F. 哈希元数据       : primes / offsets / multipliers 的自洽性，
//                         以及每层的行号落在哪张表的区间里
//   G. gate             : engram_gate / engram_q * engram_k 的尺寸与量级
//
// 用法：
//   diag_q5k_check.exe <主模型分片...> <engram 表分片...> [旧模型分片...]
//   DSV41_NOCUDA=1      跳过 E（GPU 部分）
//   DSV41_TEST_GPU=N    选卡（默认 0）
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "engram.hpp"
#include "engram_hash.hpp"
#include "engram_meta.hpp"
#include "engram_forward.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

#ifndef DSV41_NOCUDA_TOOL
#include <cuda_runtime.h>

#include "cuda/gemv_qk.cuh"
#endif

using namespace dsv41;

namespace {

// ---------------------------------------------------------------------------
// 参考实现：逐行照抄 llama.cpp（E:\llamacpp-upstream\ggml\src\ggml-quants.c）
//
// 刻意**不复用**引擎的 dequant.hpp，连结构体都重新声明一遍，
// 这样一旦引擎的结构体布局或位切片写错，两边就会出现差异。
// ---------------------------------------------------------------------------

struct RefQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(RefQ5K) == 176, "ref q5_K must be 176 bytes");

struct RefQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(RefQ6K) == 210, "ref q6_K must be 210 bytes");

struct RefIQ4NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(RefIQ4NL) == 18, "ref iq4_nl must be 18 bytes");

/// IEEE754 half -> float（标准展开，不查表）
float ref_h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    float v;
    if (e == 0) {
        const float f = static_cast<float>(m) * 5.9604644775390625e-08f;
        v = f;
    } else if (e == 31) {
        v = (m != 0) ? NAN : INFINITY;
    } else {
        const uint32_t bits = ((e + 112u) << 23) | (m << 13);
        std::memcpy(&v, &bits, 4);
    }
    return s ? -v : v;
}

/// ggml-common.h 的 get_scale_min_k4
void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

/// ggml dequantize_row_q5_K，逐行照抄
void ref_dequant_q5_K(const RefQ5K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d = ref_h2f(x[i].d);
        const float min = ref_h2f(x[i].dmin);
        int is = 0;
        uint8_t sc = 0, m = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            ref_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            ref_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
}

/// ggml dequantize_row_q6_K
void ref_dequant_q6_K(const RefQ6K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = ref_h2f(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(
                    (static_cast<int8_t>((ql[l + 0] & 0xF) |
                                         (((qh[l] >> 0) & 3) << 4))) -
                    32);
                const int8_t q2 = static_cast<int8_t>(
                    (static_cast<int8_t>((ql[l + 32] & 0xF) |
                                         (((qh[l] >> 2) & 3) << 4))) -
                    32);
                const int8_t q3 = static_cast<int8_t>(
                    (static_cast<int8_t>((ql[l + 0] >> 4) |
                                         (((qh[l] >> 4) & 3) << 4))) -
                    32);
                const int8_t q4 = static_cast<int8_t>(
                    (static_cast<int8_t>((ql[l + 32] >> 4) |
                                         (((qh[l] >> 6) & 3) << 4))) -
                    32);
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/// BF16 -> float：BF16 就是 F32 的高 16 位
void ref_dequant_bf16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&dst[i], &bits, 4);
    }
}

/// ggml kvalues_iq4nl
const float kRefIQ4NL[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f,
};

/// ggml dequantize_row_iq4_nl
void ref_dequant_iq4_nl(const RefIQ4NL* x, float* y, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = ref_h2f(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = d * kRefIQ4NL[x[i].qs[j] & 0xF];
            y[j + 16] = d * kRefIQ4NL[x[i].qs[j] >> 4];
        }
        y += 32;
    }
}

// ---------------------------------------------------------------------------
// 统计工具
// ---------------------------------------------------------------------------

double rel_l2(const float* a, const float* b, int64_t n) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (den == 0.0) return num == 0.0 ? 0.0 : 1e30;
    return std::sqrt(num / den);
}

int64_t bit_mismatch(const float* a, const float* b, int64_t n) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) ++c;
    }
    return c;
}

int64_t count_zero(const float* a, int64_t n) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (a[i] == 0.0f) ++c;
    }
    return c;
}

void stats_of(const char* tag, const float* a, int64_t n) {
    double s2 = 0.0;
    float lo = 1e30f, hi = -1e30f;
    for (int64_t i = 0; i < n; ++i) {
        s2 += static_cast<double>(a[i]) * a[i];
        if (a[i] < lo) lo = a[i];
        if (a[i] > hi) hi = a[i];
    }
    std::printf("    %-22s rms=%.6g  min=%.6g  max=%.6g  zeros=%lld/%lld\n", tag,
                std::sqrt(s2 / static_cast<double>(n)), lo, hi,
                (long long)count_zero(a, n), (long long)n);
}

/// 对比一次并打印，返回是否通过
bool compare_and_report(const char* label, const std::vector<float>& eng,
                        const std::vector<float>& ref) {
    const int64_t n = static_cast<int64_t>(eng.size());
    const double e = rel_l2(eng.data(), ref.data(), n);
    const int64_t bad = bit_mismatch(eng.data(), ref.data(), n);
    const bool ok = (e < 1e-6) && (bad == 0);
    std::printf("  %-28s L2 相对误差 = %.3e   逐位失配 %lld/%lld   %s\n", label, e,
                (long long)bad, (long long)n, ok ? "[PASS]" : "[FAIL]");
    return ok;
}

// ---------------------------------------------------------------------------
// A/B/C/D：单个张量的反量化比对
// ---------------------------------------------------------------------------

/// 把 QuantWeight 的某一行取出来（原始字节）
bool row_bytes_of(const QuantWeight& w, int64_t r, std::vector<uint8_t>* out) {
    const int64_t rb = w.row_bytes();
    if (rb <= 0 || r < 0 || r >= w.n_out) return false;
    out->assign(static_cast<size_t>(rb), 0);
    std::memcpy(out->data(), w.data + r * rb, static_cast<size_t>(rb));
    return true;
}

/// 对 type 13 / 14 / 30 / 20 做「引擎 vs 参考」逐位比对
int check_tensor_rows(const GgufLoader& loader, const std::string& name,
                      const std::vector<int64_t>& rows) {
    QuantWeight w;
    if (!weight_by_name(loader, name, &w)) {
        std::printf("  %-40s (缺席)\n", name.c_str());
        return 0;
    }
    std::printf("  %s\n    type=%d n_in=%lld n_out=%lld 行字节=%lld\n",
                name.c_str(), w.type_id, (long long)w.n_in,
                (long long)w.n_out, (long long)w.row_bytes());

    const int32_t n = static_cast<int32_t>(w.n_in);
    int fails = 0;
    for (int64_t r : rows) {
        if (r >= w.n_out) continue;
        std::vector<uint8_t> raw;
        if (!row_bytes_of(w, r, &raw)) {
            std::printf("    行 %lld 读取失败\n", (long long)r);
            ++fails;
            continue;
        }
        std::vector<float> eng(static_cast<size_t>(n), 0.0f);
        if (!dequant_row(w, r, eng.data())) {
            std::printf("    行 %lld 引擎反量化失败\n", (long long)r);
            ++fails;
            continue;
        }
        std::vector<float> ref(static_cast<size_t>(n), 0.0f);
        const char* kind = "?";
        switch (w.type_id) {
            case 13:
                kind = "Q5_K ";
                ref_dequant_q5_K(reinterpret_cast<const RefQ5K*>(raw.data()),
                                 ref.data(), n);
                break;
            case 14:
                kind = "Q6_K ";
                ref_dequant_q6_K(reinterpret_cast<const RefQ6K*>(raw.data()),
                                 ref.data(), n);
                break;
            case 30:
                kind = "BF16 ";
                ref_dequant_bf16(reinterpret_cast<const uint16_t*>(raw.data()),
                                 ref.data(), n);
                break;
            case 20:
                kind = "IQ4NL";
                ref_dequant_iq4_nl(
                    reinterpret_cast<const RefIQ4NL*>(raw.data()), ref.data(),
                    n);
                break;
            default:
                std::printf("    type %d 无参考实现，跳过\n", w.type_id);
                return fails;
        }
        char label[96];
        std::snprintf(label, sizeof(label), "%s 行 %lld", kind, (long long)r);
        if (!compare_and_report(label, eng, ref)) {
            ++fails;
            stats_of("engine", eng.data(), n);
            stats_of("reference", ref.data(), n);
        }
    }
    return fails;
}

// ---------------------------------------------------------------------------
// E：Q5_K GPU GEMV vs CPU
// ---------------------------------------------------------------------------
int check_gemv_q5k(const GgufLoader& loader, const std::string& name,
                   int32_t gpu) {
    QuantWeight w;
    if (!weight_by_name(loader, name, &w) || w.type_id != 13) {
        std::printf("  (%s 不是 Q5_K，跳过 GPU 比对)\n", name.c_str());
        return 0;
    }
#ifndef DSV41_NOCUDA_TOOL
    // 只取前 256 行，控制显存与时间
    int32_t n_rows = static_cast<int32_t>(w.n_out < 256 ? w.n_out : 256);
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int64_t rb = w.row_bytes();
    const int64_t bytes = rb * n_rows;

    cudaSetDevice(gpu);
    void *d_w = nullptr, *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_w, static_cast<size_t>(bytes)) != cudaSuccess ||
        cudaMalloc(&d_x, static_cast<size_t>(n_in) * 4) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(n_rows) * 4) != cudaSuccess) {
        std::printf("  [FAIL] cudaMalloc 失败\n");
        return 1;
    }
    cudaMemcpy(d_w, w.data, static_cast<size_t>(bytes), cudaMemcpyHostToDevice);

    std::vector<float> x(static_cast<size_t>(n_in));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(static_cast<int>((i * 37) % 101) - 50) * 0.01f;
    }
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

    const cudaError_t e = cuda::gemv_q5k(
        static_cast<const cuda::BlockQ5K*>(d_w), static_cast<const float*>(d_x),
        static_cast<float*>(d_y), n_rows, n_in, 0);
    if (e != cudaSuccess) {
        std::printf("  [FAIL] gemv_q5k 启动失败: %s\n", cudaGetErrorString(e));
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
        return 1;
    }
    cudaDeviceSynchronize();
    std::vector<float> y_gpu(static_cast<size_t>(n_rows), 0.0f);
    cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost);

    std::vector<float> y_cpu(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> row(static_cast<size_t>(n_in), 0.0f);
    for (int32_t o = 0; o < n_rows; ++o) {
        if (!dequant_row(w, o, row.data())) {
            std::printf("  [FAIL] CPU 反量化第 %d 行失败\n", o);
            break;
        }
        double acc = 0.0;
        for (int32_t i = 0; i < n_in; ++i) {
            acc += static_cast<double>(row[static_cast<size_t>(i)]) *
                   static_cast<double>(x[static_cast<size_t>(i)]);
        }
        y_cpu[static_cast<size_t>(o)] = static_cast<float>(acc);
    }

    const double err = rel_l2(y_gpu.data(), y_cpu.data(), n_rows);
    std::printf("  gemv_q5k vs CPU(%d 行) L2 相对误差 = %.3e  %s\n", n_rows, err,
                err < 1e-5 ? "[PASS]" : "[FAIL]");
    std::printf("    样例 y_gpu[0]=%.8g  y_cpu[0]=%.8g\n", y_gpu[0], y_cpu[0]);

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    return err < 1e-5 ? 0 : 1;
#else
    (void)gpu;
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// F：哈希元数据自洽性 + 层行号区间
// ---------------------------------------------------------------------------
void check_hash_meta(const GgufLoader& loader) {
    EngramMeta m;
    std::string err;
    std::printf("\n=== F. engram 哈希元数据 ===\n");
    if (!load_engram_meta(loader, &m, &err)) {
        std::printf("  load_engram_meta 失败/缺席: %s\n", err.c_str());
        return;
    }
    std::printf("  buckets=%d tables=%d compressed_vocab=%d\n", m.n_buckets,
                m.n_tables, m.compressed_vocab);

    const int32_t nb = m.n_buckets;
    for (int32_t t = 0; t < m.n_tables; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(nb);
        int64_t last_end = 0;
        int64_t sum = 0;
        for (int32_t b = 0; b < nb; ++b) {
            const int64_t off = m.offsets[base + static_cast<size_t>(b)];
            const int64_t pr = m.primes[base + static_cast<size_t>(b)];
            sum += pr;
            last_end = off + pr;
        }
        std::printf("  表%d: offsets[0..3]=%lld,%lld,%lld,%lld  末桶末尾=%lld"
                    "  primes 之和=%lld\n",
                    t, (long long)m.offsets[base],
                    (long long)m.offsets[base + 1],
                    (long long)m.offsets[base + 2],
                    (long long)m.offsets[base + 3], (long long)last_end,
                    (long long)sum);
        // offsets 是否为 primes 的前缀和？
        int bad = 0;
        int64_t acc = 0;
        for (int32_t b = 0; b < nb; ++b) {
            if (m.offsets[base + static_cast<size_t>(b)] != acc) ++bad;
            acc += m.primes[base + static_cast<size_t>(b)];
        }
        std::printf("        offsets == cumsum(primes) ? %s（%d 处不符）\n",
                    bad == 0 ? "是" : "否", bad);
        std::printf("        表%d 首桶起始行 = %lld  <-- %s\n", t,
                    (long long)m.offsets[base],
                    m.offsets[base] == 0
                        ? "从 0 开始（层内相对偏移，不是全局行号！）"
                        : "全局行号");
    }
    std::printf("  num_embeddings(参考期望) = [384006168, 384016682]\n");
    std::printf("  multipliers(%zu) =", m.multipliers.size());
    for (size_t i = 0; i < m.multipliers.size(); ++i) {
        std::printf(" %lld", (long long)m.multipliers[i]);
    }
    std::printf("\n    注意：形状 (max_ngram, n_engram_layers)，即扁平后\n"
                "          前 %d 个 = 第 1 个 engram 层的乘数，\n"
                "          后 %d 个 = 第 2 个 engram 层的乘数（每层独立 RNG）\n",
                4, 4);

    // ---- 旧格式（KV 元数据）里的同一组数组，用于确认「相对 vs 全局」约定 ----
    {
        const auto& ho = loader.meta_int_array("deepseek41.ple.head_offsets");
        const auto& hv = loader.meta_int_array("deepseek41.ple.head_vocab_sizes");
        const auto& lm = loader.meta_int_array("deepseek41.ple.layer_multipliers");
        const auto& pl = loader.meta_int_array("deepseek41.ple.layers");
        std::printf("\n  [KV 元数据] ple.layers=%zu  ple.head_offsets=%zu  "
                    "ple.head_vocab_sizes=%zu  ple.layer_multipliers=%zu\n",
                    pl.size(), ho.size(), hv.size(), lm.size());
        if (ho.size() >= 25) {
            std::printf("    head_offsets[0..3] = %lld,%lld,%lld,%lld\n",
                        (long long)ho[0], (long long)ho[1], (long long)ho[2],
                        (long long)ho[3]);
            std::printf("    head_offsets[24..27] = %lld,%lld,%lld,%lld  <-- "
                        "第二层的首桶\n",
                        (long long)ho[24], (long long)ho[25], (long long)ho[26],
                        (long long)ho[27]);
        }
        if (hv.size() >= 25) {
            std::printf("    head_vocab_sizes[0]=%lld  [24]=%lld\n",
                        (long long)hv[0], (long long)hv[24]);
        }
        if (lm.size() >= 8) {
            std::printf("    layer_multipliers(%zu) =", lm.size());
            for (size_t i = 0; i < lm.size() && i < 12; ++i) {
                std::printf(" %lld", (long long)lm[i]);
            }
            std::printf("\n");
        }
    }

    // ---- 每个 engram 层实际产出的行号落在哪 ----
    EngramHasher hasher;
    std::string herr;
    if (!hasher.build(loader, &herr)) {
        std::printf("  hasher 构建失败: %s\n", herr.c_str());
        return;
    }
    std::printf("\n  %s", hasher.describe().c_str());

    // 合成一段压缩 token 序列
    int32_t toks[16];
    for (int i = 0; i < 16; ++i) toks[i] = (i * 7919 + 13) % 99092;
    const int32_t ncols = hasher.n_hash_cols();
    std::vector<int64_t> ids(static_cast<size_t>(ncols), 0);

    for (const auto& lh : {1, 14}) {
        if (!hasher.has_layer(lh)) continue;
        hasher.hash_at(toks, 15, lh, ids.data());
        int64_t lo = ids[0], hi = ids[0];
        int64_t in_t0 = 0, in_t1 = 0;
        for (int32_t i = 0; i < ncols; ++i) {
            const int64_t v = ids[static_cast<size_t>(i)];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (v < 384006168) ++in_t0;
            else ++in_t1;
        }
        std::printf("\n  层 %d: hash 行号 [%lld .. %lld]  其中 <384006168 的 %lld 个，"
                    ">=384006168 的 %lld 个\n",
                    lh, (long long)lo, (long long)hi, (long long)in_t0,
                    (long long)in_t1);
        std::printf("        前 6 个行号:");
        for (int32_t i = 0; i < 6 && i < ncols; ++i) {
            std::printf(" %lld", (long long)ids[static_cast<size_t>(i)]);
        }
        std::printf("\n");
    }

    // ---- 层 14 用「自己的乘数」vs「层 1 的乘数」 ----
    //
    // 官方 engram.py:150 compute_hash_multipliers 用 np.random.default_rng(10007*layer_id)
    // **每层独立**。GGUF 的 engram_multipliers 是 (max_ngram, n_layers) = (4,2) = 8 个值，
    // 前 4 个属于 engram layer_ids[0]，后 4 个属于 layer_ids[1]。
    if (m.multipliers.size() >= 8 && m.n_buckets > 0 && m.n_tables > 1) {
        const int32_t nb = m.n_buckets;
        const int32_t tbl = 1;   // 第 2 个 engram 层用第 2 张表
        auto hash_with = [&](const int64_t* mult, int64_t* out) {
            int64_t rolling = static_cast<int64_t>(toks[0]) * mult[0];
            int32_t w = 0;
            for (int32_t i = 1; i < 4; ++i) {
                rolling ^= static_cast<int64_t>(toks[i]) * mult[i];
                for (int32_t hd = 0; hd < 8; ++hd) {
                    const size_t idx = static_cast<size_t>(tbl) * nb +
                                       static_cast<size_t>((i - 1) * 8 + hd);
                    const int64_t mod = m.primes[idx];
                    const int64_t off = m.offsets[idx];
                    int64_t v = rolling % mod;
                    if (v < 0) v += mod;
                    out[w++] = v + off;
                }
            }
        };
        std::vector<int64_t> a(24), b(24);
        hash_with(&m.multipliers[0], a.data());   // 当前实现：层 1 的乘数
        hash_with(&m.multipliers[4], b.data());   // 正确：层 14 自己的乘数
        int64_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) ++diff;
        }
        std::printf("\n  层 14 的行号：用层1乘数 vs 用层14自己的乘数 -> 24 个里 %lld 个不同\n",
                    (long long)diff);
        std::printf("    用层1乘数  :");
        for (int i = 0; i < 4; ++i) std::printf(" %lld", (long long)a[i]);
        std::printf("\n    用自己的乘数:");
        for (int i = 0; i < 4; ++i) std::printf(" %lld", (long long)b[i]);
        std::printf("\n");
    }

    // ---- pad_id 是否经过 token_map ----
    {
        const int64_t raw_pad = loader.meta_int("deepseek41.engram_pad_token_id", 2);
        std::printf("\n  engram_pad_token_id = %lld", (long long)raw_pad);
        if (raw_pad >= 0 &&
            static_cast<size_t>(raw_pad) < m.token_map.size()) {
            std::printf("  token_map[%lld] = %d  %s\n", (long long)raw_pad,
                        m.token_map[static_cast<size_t>(raw_pad)],
                        m.token_map[static_cast<size_t>(raw_pad)] == raw_pad
                            ? "(相同)"
                            : "(不同！pad 必须先映射)");
        } else {
            std::printf("\n");
        }
    }
}

// ---------------------------------------------------------------------------
// G：gate
// ---------------------------------------------------------------------------
void check_gate(const GgufLoader& loader, int32_t layer_id) {
    std::printf("\n=== G. 层 %d 的 gate ===\n", layer_id);
    const std::string p = "blk." + std::to_string(layer_id) + ".";
    for (const char* nm : {"engram_gate.weight", "engram_q.weight",
                           "engram_k.weight"}) {
        const TensorRef* t = loader.find(p + nm);
        if (!t) {
            std::printf("  %s%s : 缺席\n", p.c_str(), nm);
            continue;
        }
        std::printf("  %s%s : type=%d shape=[", p.c_str(), nm,
                    static_cast<int>(t->type));
        for (size_t i = 0; i < t->shape.size(); ++i) {
            std::printf("%s%lld", i ? "," : "", (long long)t->shape[i]);
        }
        std::printf("] bytes=%lld\n", (long long)t->n_bytes);
    }

    std::vector<float> gate, qw, kw;
    QuantWeight w;
    auto load_all = [&](const std::string& nm, std::vector<float>* dst) -> bool {
        if (!weight_by_name(loader, nm, &w)) return false;
        const int64_t n = w.n_in * w.n_out;
        dst->assign(static_cast<size_t>(n), 0.0f);
        if (!dequant_by_type(w.type_id, w.data, dst->data(),
                             static_cast<int32_t>(n))) {
            return false;
        }
        return true;
    };
    const bool has_gate = load_all(p + "engram_gate.weight", &gate);
    const bool has_q = load_all(p + "engram_q.weight", &qw);
    const bool has_k = load_all(p + "engram_k.weight", &kw);
    if (has_gate) stats_of("engram_gate", gate.data(), (int64_t)gate.size());
    if (has_q) stats_of("engram_q", qw.data(), (int64_t)qw.size());
    if (has_k) stats_of("engram_k", kw.data(), (int64_t)kw.size());
    if (has_q && has_k && qw.size() == kw.size()) {
        std::vector<float> prod(qw.size());
        for (size_t i = 0; i < qw.size(); ++i) prod[i] = qw[i] * kw[i];
        stats_of("q*k (元素对应)", prod.data(), (int64_t)prod.size());
        // 每 hc 副本的 rms，检查是否有副本全 0（展平顺序错会这样）
        const int32_t dim = 5120;
        if (prod.size() % static_cast<size_t>(dim) == 0) {
            const int32_t hc = static_cast<int32_t>(prod.size()) / dim;
            for (int32_t c = 0; c < hc; ++c) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "  prod[hc=%d]", c);
                stats_of(tag, prod.data() + static_cast<int64_t>(c) * dim, dim);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf(
            "用法: %s <gguf 分片1> [分片2 ...]\n"
            "  必须包含主模型 4 片 + engram 表分片（part5），\n"
            "  可选再给旧模型分片以对照 engram_kv / engram_gate。\n",
            argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);

    int32_t gpu = 0;
    if (const char* g = std::getenv("DSV41_TEST_GPU")) gpu = std::atoi(g);

    GgufLoader loader;
    std::string err;
    std::printf("=== 0. 加载 %zu 个分片 ===\n", shards.size());
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("  分片 %d  张量 %d  总字节 %.2f GiB\n", loader.stats().n_shards,
                loader.stats().n_tensors,
                static_cast<double>(loader.stats().total_tensor_bytes) /
                    (1024.0 * 1024.0 * 1024.0));

    // ---- 关键张量清单 ----
    std::printf("\n=== 关键张量清单 ===\n");
    static const char* kNames[] = {
        "blk.1.engram_wkv.weight",  "blk.14.engram_wkv.weight",
        "blk.1.engram_k.weight",    "blk.1.engram_q.weight",
        "blk.14.engram_k.weight",   "blk.14.engram_q.weight",
        "blk.1.engram_kv.weight",   "blk.1.engram_gate.weight",
        "blk.14.engram_kv.weight",  "blk.14.engram_gate.weight",
        "per_layer_token_embd.weight",
        "engram_token_map.weight",  "engram_primes.weight",
        "engram_offsets.weight",    "engram_multipliers.weight",
    };
    for (const char* nm : kNames) {
        const TensorRef* t = loader.find(nm);
        if (!t) {
            std::printf("  %-34s (缺席)\n", nm);
            continue;
        }
        std::printf("  %-34s type=%-2d shape=[", nm,
                    static_cast<int>(t->type));
        for (size_t i = 0; i < t->shape.size(); ++i) {
            std::printf("%s%lld", i ? "," : "", (long long)t->shape[i]);
        }
        std::printf("] bytes=%lld\n", (long long)t->n_bytes);
    }

    int fails = 0;

    // ---- A. Q5_K ----
    std::printf("\n=== A. Q5_K（type 13）引擎 vs ggml dequantize_row_q5_K ===\n");
    fails += check_tensor_rows(loader, "blk.1.engram_wkv.weight",
                               {0, 1, 17, 256, 25599});
    fails += check_tensor_rows(loader, "blk.14.engram_wkv.weight", {0, 1, 777});

    // ---- B. Q6_K（旧布局对照）----
    std::printf("\n=== B. Q6_K（type 14，旧 engram_kv 对照）===\n");
    fails += check_tensor_rows(loader, "blk.1.engram_kv.weight", {0, 1});

    // ---- C. BF16 ----
    std::printf("\n=== C. BF16（type 30）引擎 vs (bits<<16) ===\n");
    fails += check_tensor_rows(loader, "blk.1.engram_k.weight", {0, 1, 3});
    fails += check_tensor_rows(loader, "blk.1.engram_q.weight", {0, 3});
    fails += check_tensor_rows(loader, "blk.14.engram_k.weight", {0, 3});

    // ---- D. IQ4_NL（engram 表）----
    std::printf("\n=== D. IQ4_NL（type 20，per_layer_token_embd）===\n");
    fails += check_tensor_rows(loader, "per_layer_token_embd.weight",
                               {0, 1, 1000000, 384006168, 768022849});

    // ---- E. GPU GEMV ----
    std::printf("\n=== E. Q5_K GPU GEMV vs CPU ===\n");
    if (std::getenv("DSV41_NOCUDA") != nullptr) {
        std::printf("  (DSV41_NOCUDA 已设，跳过)\n");
    } else {
        fails += check_gemv_q5k(loader, "blk.1.engram_wkv.weight", gpu);
    }

    // ---- F. 哈希元数据 ----
    check_hash_meta(loader);

    // ---- G. gate ----
    check_gate(loader, 1);
    check_gate(loader, 14);

    std::printf("\n=== 结论：%s ===\n", fails == 0 ? "反量化全部逐位一致" : "存在反量化失配");
    return fails == 0 ? 0 : 1;
}
