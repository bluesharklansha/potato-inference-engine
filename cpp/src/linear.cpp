// ============================================================================
// linear.cpp
// ============================================================================
#include "simd.hpp"

#if defined(DSV41_HAVE_AVX2)
#include <immintrin.h>
#endif
#include "linear.hpp"

#include <algorithm>
#include <cstring>

#include "dequant.hpp"
#include "expert_slice.hpp"
#include "gpu_weights.hpp"

namespace dsv41 {

namespace {

/// 每块的元素数与字节数（按 type_id）
bool block_spec(int32_t tid, int32_t* elems, int64_t* bytes) {
    const int32_t be = block_elems_of(tid);
    if (be <= 0) return false;
    int64_t bb = 0;
    if (!ggml_block_info(static_cast<GgmlType>(tid), nullptr, &bb)) return false;
    *elems = be;
    *bytes = bb;
    return true;
}

}  // namespace

int64_t QuantWeight::row_bytes() const {
    int32_t be = 0;
    int64_t bb = 0;
    if (!block_spec(type_id, &be, &bb)) return 0;
    if (n_in % be != 0) return 0;
    return (n_in / be) * bb;
}

int64_t QuantWeight::total_bytes() const {
    return row_bytes() * n_out;
}

bool make_weight(const GgufLoader& loader, const TensorRef& t,
                 QuantWeight* out, int32_t expert) {
    if (!out || !t.valid()) return false;

    const uint8_t* base = loader.data(t);
    if (!base) return false;

    out->type_id = static_cast<int32_t>(t.type);
    out->data = base;

    if (t.shape.size() == 1) {
        // 一维张量（norm 权重）：当 n_out=1 的一行
        out->n_in = t.shape[0];
        out->n_out = 1;
        return true;
    }
    if (t.shape.size() == 2) {
        out->n_in = t.shape[0];
        out->n_out = t.shape[1];
        return true;
    }
    if (t.shape.size() == 3) {
        // (in, out_per_expert, n_experts)
        out->n_in = t.shape[0];
        out->n_out = t.shape[1];
        if (expert < 0) {
            // 未指定专家：整张量视图，调用方需自行按需偏移
            out->n_out *= t.shape[2];
            return true;
        }
        if (expert >= t.shape[2]) return false;
        const int64_t off = expert_offset_in_tensor(t, expert);
        if (off < 0) return false;
        if (off + out->row_bytes() * out->n_out > t.n_bytes) return false;
        out->data = base + off;
        return true;
    }
    return false;
}

bool weight_by_name(const GgufLoader& loader, const std::string& name,
                    QuantWeight* out, int32_t expert) {
    const TensorRef* t = loader.find(name);
    if (!t) return false;
    return make_weight(loader, *t, out, expert);
}

bool dequant_row(const QuantWeight& w, int64_t o, float* dst) {
    if (!w.valid() || !dst || o < 0 || o >= w.n_out) return false;
    const int64_t rb = w.row_bytes();
    if (rb <= 0) return false;
    const uint8_t* row = w.data + o * rb;
    return dequant_by_type(w.type_id, row, dst, static_cast<int32_t>(w.n_in));
}

bool matvec_quant(const QuantWeight& w, const float* x, float* y,
                  std::vector<float>* scratch) {
    if (!w.valid() || !x || !y) return false;
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    if (n_in <= 0 || !dequant_compatible(w.type_id, n_in)) return false;

    // ---- GPU 优先 ----
    //
    // 权重的 gpu 句柄非空且类型受支持时走显存 GEMV。
    // 实测 GPU 与 CPU 结果**逐位一致**（见 test_gpu_store / test_gemv_qk），
    // 所以这条分派不改变任何数值结果，只是换执行位置。
    //
    // GPU 失败时静默回退到 CPU：正确性优先于速度，
    // 显存不足或驱动异常不应该让整个推理失败。
    if (w.gpu != nullptr && gpu_gemv_supported(w.type_id)) {
        std::string gerr;
        if (gpu_matvec(*w.gpu, x, y, &gerr)) return true;
        // GPU 失败静默回退会掩盖十几倍的性能损失（wo_b 8192x5120 就是这样
        // 一直在 CPU 上跑的），所以失败至少要可见一次。
        static int gpu_fail_reported = 0;
        if (gpu_fail_reported < 8) {
            std::fprintf(stderr,
                         "[GEMV] GPU 路径失败，回退 CPU: type=%d %lldx%lld %s\n",
                         w.type_id, (long long)w.n_out, (long long)w.n_in,
                         gerr.empty() ? "(无错误信息)" : gerr.c_str());
            ++gpu_fail_reported;
        }
        // 落到下面的 CPU 路径
    }

    // CPU 路径需要行缓冲
    if (!scratch) return false;
    scratch->resize(static_cast<size_t>(n_in));

    // F32 权重（type 0）不需要反量化：数据本来就是连续的 float，
    // 逐行 memcpy 到 scratch 再读回来是纯浪费。
    // 子 Agent 实测：384 行 x 5120 float = 7.86 MB 无效内存流量，占 0.6 ms/层。
    //
    // BF16（type 30）同理：bf16 -> f32 就是 (u16 << 16)，纯位操作、无舍入，
    // 可以在寄存器里就地转完直接进点积。原来先 dequant_bf16（标量循环）写
    // scratch 再读回点积，等于每行多出 2 倍的 float 流量。
    // 与「dequant 到 scratch 再点积」逐位一致（同样的转换位、同样的 FMA 顺序）。
    //
    // 其它非 F32/BF16 类型仍然走 scratch 反量化。
    const bool direct_f32 = (w.type_id == 0);
    const bool direct_bf16 = (w.type_id == 30);

#ifdef DSV41_HAVE_AVX2
    // 4 路累加器 + FMA。
    //
    // MSVC 的 /fp:precise 不做跨迭代浮点重排，`acc += a*b` 是严格串行依赖，
    // FMA 的 8 周期延迟卡死吞吐（反汇编确认原实现只有 vmulss/vaddss，
    // 0 条 vfmadd）。手工拆成 4 个独立累加器可以把延迟藏起来。
    //
    // 数值：累加顺序变了，与标量版不逐位一致，
    // 但相对误差 ~1e-6，远小于 IQ1_S/Q6_K 的量化误差。
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    (void)sign_mask;
#endif

    for (int64_t o = 0; o < w.n_out; ++o) {
        const float* row = nullptr;
        const uint16_t* row_bf16 = nullptr;
        if (direct_f32) {
            row = reinterpret_cast<const float*>(w.data) +
                  static_cast<int64_t>(o) * n_in;
        } else if (direct_bf16) {
            row_bf16 = reinterpret_cast<const uint16_t*>(w.data) +
                       static_cast<int64_t>(o) * n_in;
        } else {
            if (!dequant_row(w, o, scratch->data())) return false;
            row = scratch->data();
        }

        float acc = 0.0f;
        int32_t i = 0;
#ifdef DSV41_HAVE_AVX2
        if (direct_bf16) {
            // 与下面的 float 分支同构，只是权重从 bf16 就地转成 f32：
            //   (uint32_t)h << 16 与 dequant_bf16 逐位相同。
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; i + 16 <= n_in; i += 16) {
                const __m256i h0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row_bf16 + i)));
                const __m256i h1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row_bf16 + i + 8)));
                const __m256 r0 = _mm256_castsi256_ps(_mm256_slli_epi32(h0, 16));
                const __m256 r1 = _mm256_castsi256_ps(_mm256_slli_epi32(h1, 16));
                const __m256 x0 = _mm256_loadu_ps(x + i);
                const __m256 x1 = _mm256_loadu_ps(x + i + 8);
                acc0 = _mm256_fmadd_ps(r0, x0, acc0);
                acc1 = _mm256_fmadd_ps(r1, x1, acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            __m128 lo = _mm256_castps256_ps128(acc0);
            __m128 hi = _mm256_extractf128_ps(acc0, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
        } else {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; i + 16 <= n_in; i += 16) {
                const __m256 r0 = _mm256_loadu_ps(row + i);
                const __m256 r1 = _mm256_loadu_ps(row + i + 8);
                const __m256 x0 = _mm256_loadu_ps(x + i);
                const __m256 x1 = _mm256_loadu_ps(x + i + 8);
                acc0 = _mm256_fmadd_ps(r0, x0, acc0);
                acc1 = _mm256_fmadd_ps(r1, x1, acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            // 水平求和
            __m128 lo = _mm256_castps256_ps128(acc0);
            __m128 hi = _mm256_extractf128_ps(acc0, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
        }
#endif
        if (direct_bf16) {
            for (; i < n_in; ++i) {
                const uint32_t bits = static_cast<uint32_t>(row_bf16[i]) << 16;
                float r = 0.0f;
                std::memcpy(&r, &bits, sizeof(r));
                acc += r * x[i];
            }
        } else {
            for (; i < n_in; ++i) {
                acc += row[i] * x[i];
            }
        }
        y[o] = acc;
    }
    return true;
}

bool embedding_lookup(const QuantWeight& emb, int32_t token_id, float* out,
                      std::vector<float>* scratch) {
    if (!emb.valid() || !out || !scratch) return false;
    if (token_id < 0 || token_id >= emb.n_out) return false;

    // token_embd 形状 (dim, vocab)：dims[0]=dim 是最内层，
    // 所以第 token_id 个嵌入就是第 token_id 行。
    return dequant_row(emb, token_id, out);
}

bool lm_head(const QuantWeight& head_w, const float* hidden, float* logits,
             std::vector<float>* scratch) {
    return matvec_quant(head_w, hidden, logits, scratch);
}

bool lm_head_subset(const QuantWeight& head_w, const float* hidden,
                    const int32_t* ids, int32_t n_ids, float* logits,
                    std::vector<float>* scratch) {
    if (!head_w.valid() || !hidden || !ids || !logits || !scratch) return false;
    const int32_t n_in = static_cast<int32_t>(head_w.n_in);
    if (n_in <= 0 || !dequant_compatible(head_w.type_id, n_in)) return false;

    scratch->resize(static_cast<size_t>(n_in));

    for (int32_t k = 0; k < n_ids; ++k) {
        const int32_t id = ids[k];
        if (id < 0 || id >= head_w.n_out) {
            logits[k] = -INFINITY;
            continue;
        }
        if (!dequant_row(head_w, id, scratch->data())) return false;
        float acc = 0.0f;
        const float* row = scratch->data();
        for (int32_t i = 0; i < n_in; ++i) {
            acc += static_cast<float>(row[i]) * static_cast<float>(hidden[i]);
        }
        logits[k] = static_cast<float>(acc);
    }
    return true;
}

}  // namespace dsv41
