// ============================================================================
// gemv_qk_xb.cu —— x-batched（多 token）量化 GEMV
//
// 目的：prefill 时一批 n 个 token 共用同一份权重。现有 gemv_q5k 每次只算
// 1 个 token，权重读一遍只用一次 —— 实测 wo_a（8 组 4096x1024）只有
// 10.6 GB/s，而 wo_b（单次 8192x5120）能到 111 GB/s。prefill 的 attention
// 部分每 token 要读 2.07 GB 权重，正好是这个病。
//
// 这里 grid.y 走 token 分块：一个权重块读进寄存器后，对 T 个 token 各乘一次。
// 权重流量降为 1/T。
//
// 数值：每个输出 (token, row) 的累加顺序与 gemv_q5k_tile 完全一致，
// 所以结果是**逐位相同**的（可用 diag_xb_verify 对比验证）。
// ============================================================================
#include "cuda/gemv_qk.cuh"

namespace dsv41 {
namespace cuda {
namespace {

__device__ __forceinline__ float h2f_xb(uint16_t h) {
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

__device__ __forceinline__ void get_scale_min_k4_xb(int j, const uint8_t* q,
                                                    int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = ((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4);
    }
}

// Q5_K x-batched：R 行/块，WPR 个 warp 分摊一行，T 个 token/块。
// x 布局 [n_tok][n_cols]；y 布局 [n_tok][n_rows]。
template <int32_t WPR, int32_t R, int32_t T>
__global__ __launch_bounds__(32 * WPR) void gemv_q5k_xb_tile(
    const BlockQ5K* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols, int32_t n_tok) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    const int32_t t0 = blockIdx.y * T;
    if (row0 >= n_rows || t0 >= n_tok) return;

    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);
    const int32_t ntok_here = min(T, n_tok - t0);

    const BlockQ5K* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) *
                          nblk;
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

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        // 先把 T 个 token 在本块的 8 个 x 值取出来（越界 token 钳到 t0，结果丢弃）
        float xv[T][8];
#pragma unroll
        for (int32_t t = 0; t < T; ++t) {
            const int32_t tt = (t < ntok_here) ? (t0 + t) : t0;
            const float* xb = x + static_cast<int64_t>(tt) * n_cols +
                              static_cast<int64_t>(bi) * kQKBlockElems;
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) xv[t][k] = __ldg(xb + lane + k * 32);
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                xv[t][4 + k] = __ldg(xb + 128 + lane + k * 32);
            }
        }
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ5K& blk = rowp[r][bi];
                const float d = h2f_xb(blk.d);
                const float dmin = h2f_xb(blk.dmin);
#pragma unroll
                for (int32_t g = 0; g < 4; ++g) {
                    int sc1, m1, sc2, m2;
                    get_scale_min_k4_xb(2 * g + 0, blk.scales, &sc1, &m1);
                    get_scale_min_k4_xb(2 * g + 1, blk.scales, &sc2, &m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float m1f = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float m2f = dmin * static_cast<float>(m2);

                    const uint8_t qh = blk.qh[lane];
                    const uint8_t qs = blk.qs[g * 32 + lane];
                    const int32_t hi1 = (qh & (1u << (2 * g))) ? 16 : 0;
                    const int32_t hi2 = (qh & (2u << (2 * g))) ? 16 : 0;
                    const float v1 =
                        d1 * static_cast<float>((qs & 0x0F) + hi1) - m1f;
                    const float v2 =
                        d2 * static_cast<float>((qs >> 4) + hi2) - m2f;
#pragma unroll
                    for (int32_t t = 0; t < T; ++t) {
                        acc[t][r][(2 * g) & 3] =
                            fmaf(v1, xv[t][2 * g + 0], acc[t][r][(2 * g) & 3]);
                        acc[t][r][(2 * g + 1) & 3] =
                            fmaf(v2, xv[t][2 * g + 1],
                                 acc[t][r][(2 * g + 1) & 3]);
                    }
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
            for (int32_t wp = 0; wp < WPR; ++wp) s += sred[(wp * T + tt) * R + rr];
            y[static_cast<int64_t>(t0 + tt) * n_rows + row0 + rr] = s;
        }
    }
}

}  // namespace

cudaError_t gemv_q5k_batched(const BlockQ5K* weights, const float* x, float* y,
                             int32_t n_rows, int32_t n_cols, int32_t n_tok,
                             cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0 || n_tok <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;
    constexpr int32_t T = 4;
    const dim3 grid((n_rows + 1) / 2, (n_tok + T - 1) / T);
    gemv_q5k_xb_tile<2, 2, T><<<grid, 64, 0, stream>>>(weights, x, y, n_rows,
                                                       n_cols, n_tok);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
