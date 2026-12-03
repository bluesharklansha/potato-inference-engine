// ============================================================================
// gemv_q8_xb.cu —— Q8_0 的 x-batched（多 token）GEMV
//
// 与 gemv_q8_0_tile 完全相同的 4 块展开 + 尾巴轮转结构，只是把累加器加了
// 一个 T（token）维度：权重块读进寄存器后，对 T 个 token 各乘一次。
// 每个 (token,row,acc) 的累加次序与单 token 版一致 -> 结果逐位相同。
//
// 用途：prefill 时 attention 的 q_a（5120->1280）与 kv（5120->512）都是 Q8_0，
// 每 token 各读一遍权重；批量后权重流量降为 1/T。
// ============================================================================
#include "cuda/gemv_q8.cuh"

namespace dsv41 {
namespace cuda {
namespace {

// 与 gemv_q8.cu 里的定义一致（那边是文件内 constexpr，这里本地放一份）
constexpr int32_t kQ8BlockElems = 32;

__device__ __forceinline__ float q8_h2f_xb(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = (frac != 0) ? __int_as_float(0x7fffffff) : __int_as_float(0x7f800000);
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        v = __uint_as_float(bits);
    }
    return sign ? -v : v;
}

// x 布局 [n_tok][n_cols]；y 布局 [n_tok][n_rows]
template <int32_t WPR, int32_t R, int32_t T>
__global__ __launch_bounds__(32 * WPR) void gemv_q8_0_xb_tile(
    const BlockQ8_0G* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols, int32_t n_tok) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    const int32_t t0 = blockIdx.y * T;
    if (row0 >= n_rows || t0 >= n_tok) return;

    const int32_t nb = n_cols / kQ8BlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);
    const int32_t ntok_here = min(T, n_tok - t0);

    const BlockQ8_0G* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nb;
    }

    float acc[T][R][4];
#pragma unroll
    for (int32_t t = 0; t < T; ++t) {
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
#pragma unroll
            for (int32_t a = 0; a < 4; ++a) acc[t][r][a] = 0.0f;
        }
    }

    int32_t bi = warp;
    // 每次吃 4 个块（与单 token 版相同），内层对 T 个 token 各累加一次
    for (; bi + 3 * WPR < nb; bi += 4 * WPR) {
        float xv[T][4];
#pragma unroll
        for (int32_t t = 0; t < T; ++t) {
            const int32_t tt = (t < ntok_here) ? (t0 + t) : t0;
            const float* xr = x + static_cast<int64_t>(tt) * n_cols;
            xv[t][0] = __ldg(xr + static_cast<int64_t>(bi) * kQ8BlockElems + lane);
            xv[t][1] = __ldg(xr + static_cast<int64_t>(bi + WPR) * kQ8BlockElems + lane);
            xv[t][2] = __ldg(xr + static_cast<int64_t>(bi + 2 * WPR) * kQ8BlockElems + lane);
            xv[t][3] = __ldg(xr + static_cast<int64_t>(bi + 3 * WPR) * kQ8BlockElems + lane);
        }
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ8_0G& b0 = rowp[r][bi];
                const BlockQ8_0G& b1 = rowp[r][bi + WPR];
                const BlockQ8_0G& b2 = rowp[r][bi + 2 * WPR];
                const BlockQ8_0G& b3 = rowp[r][bi + 3 * WPR];
                const float v0 =
                    q8_h2f_xb(b0.d) * static_cast<float>(b0.qs[lane]);
                const float v1 =
                    q8_h2f_xb(b1.d) * static_cast<float>(b1.qs[lane]);
                const float v2 =
                    q8_h2f_xb(b2.d) * static_cast<float>(b2.qs[lane]);
                const float v3 =
                    q8_h2f_xb(b3.d) * static_cast<float>(b3.qs[lane]);
#pragma unroll
                for (int32_t t = 0; t < T; ++t) {
                    acc[t][r][0] = fmaf(v0, xv[t][0], acc[t][r][0]);
                    acc[t][r][1] = fmaf(v1, xv[t][1], acc[t][r][1]);
                    acc[t][r][2] = fmaf(v2, xv[t][2], acc[t][r][2]);
                    acc[t][r][3] = fmaf(v3, xv[t][3], acc[t][r][3]);
                }
            }
        }
    }
    // 尾巴：不足 4 个块的走单块，轮转进 4 路累加器（与单 token 版一致）
    int32_t tail = 0;
    for (; bi < nb; bi += WPR) {
        float xv[T];
#pragma unroll
        for (int32_t t = 0; t < T; ++t) {
            const int32_t tt = (t < ntok_here) ? (t0 + t) : t0;
            xv[t] = __ldg(x + static_cast<int64_t>(tt) * n_cols +
                          static_cast<int64_t>(bi) * kQ8BlockElems + lane);
        }
        const int32_t a = tail & 3;
        ++tail;
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ8_0G& b = rowp[r][bi];
                const float v =
                    q8_h2f_xb(b.d) * static_cast<float>(b.qs[lane]);
#pragma unroll
                for (int32_t t = 0; t < T; ++t) {
                    acc[t][r][a] = fmaf(v, xv[t], acc[t][r][a]);
                }
            }
        }
    }

    __shared__ float sred[WPR * T * R];
#pragma unroll
    for (int32_t t = 0; t < T; ++t) {
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            float a = (acc[t][r][0] + acc[t][r][1]) +
                      (acc[t][r][2] + acc[t][r][3]);
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (lane == 0) sred[(warp * T + t) * R + r] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < T * R) {
        const int32_t tt = threadIdx.x / R;
        const int32_t rr = threadIdx.x % R;
        if (tt < ntok_here && row0 + rr < n_rows) {
            float s = 0.0f;
#pragma unroll
            for (int32_t wp = 0; wp < WPR; ++wp) {
                s += sred[(wp * T + tt) * R + rr];
            }
            y[static_cast<int64_t>(t0 + tt) * n_rows + row0 + rr] = s;
        }
    }
}

}  // namespace

cudaError_t gemv_q8_0_batched(const BlockQ8_0G* weights, const float* x,
                              float* y, int32_t n_rows, int32_t n_cols,
                              int32_t n_tok, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0 || n_tok <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQ8BlockElems != 0) return cudaErrorInvalidValue;
    constexpr int32_t T = 4;
    const dim3 grid((n_rows + 1) / 2, (n_tok + T - 1) / T);
    gemv_q8_0_xb_tile<2, 2, T><<<grid, 64, 0, stream>>>(weights, x, y, n_rows,
                                                        n_cols, n_tok);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
