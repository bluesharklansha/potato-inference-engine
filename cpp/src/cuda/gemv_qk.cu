// ============================================================================
// gemv_qk.cu
// ============================================================================
#include "cuda/gemv_qk.cuh"

namespace dsv41 {
namespace cuda {

namespace {

__device__ __forceinline__ float h2f(uint16_t h) {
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

    // (see git history for original comment)
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q,
                                                 int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = ((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Q6_K / Q5_K 的 tile kernel：一个 block 处理 R 行，每行由 WPR 个 warp 分摊。
//
// lane → 元素映射（沿用 gemv_q6k_warp_kernel 里 nblk<32 分支的映射）：
//   32 个 lane 对应块内 32 个「列位置」l，每个 lane 负责
//   l、l+32、l+64、l+96（半块 0）与 128+l…（半块 1），共 8 个元素。
//   这样 ql[l]、ql[l+32]、qh[l] 在 warp 内各自是连续 32 字节 → 每条 warp 指令
//   恰好取满一个 32B sector。
//
// 为什么这么改（实测数据见 tools/diag_gemv_bench.cu --sweep）：
//   1) 旧的 gemv_q6k_kernel 是「一行一个 block」，blockDim 取 32/64/128 覆盖
//      nblk。wo_b 的 nblk=32，于是 128 个线程里只有 32 个有活（75% 空转），
//      实测 11 GB/s；而同一个缓冲区用对齐 float4 顺序读能到 410 GB/s。
//   2) 单个 acc 是一条串行 FMA 依赖链（iq1s.cu 早先踩过同样的坑：改成 4 路
//      独立累加器后专家部分快了 41%）。这里按元素位置拆成 4 路，
//      让 FMA 延迟互相掩盖。
//   3) 组外量（d、scale、x 基址）提到循环外；x 的 8 个值只取一次，
//      被同一 warp 负责的 R 行复用，行内的解码次序与旧 kernel 逐项一致。
// ---------------------------------------------------------------------------
template <int32_t WPR, int32_t R>
__global__ __launch_bounds__(32 * WPR) void gemv_q6k_tile(
    const BlockQ6K* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    // 行数不足时把多出来的指针钳到第 0 行，保证地址合法，结果丢弃
    const BlockQ6K* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    const int32_t is = lane >> 4;   // 块内 8 个 16 元素子块，本 lane 属于哪一半

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * kQKBlockElems;
        // 本 lane 的 8 个 x 值，与行无关 → 只取一次，被 R 行复用
        float xv[8];
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[k] = __ldg(xb + lane + k * 32);
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[4 + k] = __ldg(xb + 128 + lane + k * 32);

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ6K& blk = rowp[r][bi];
                const float d = h2f(blk.d);
#pragma unroll
                for (int32_t ib = 0; ib < 2; ++ib) {
                    const uint8_t* ql = blk.ql + ib * 64;
                    const uint8_t* qh = blk.qh + ib * 32;
                    const int8_t* sc = blk.scales + ib * 8;

                    const int32_t q1 =
                        (ql[lane] & 0x0F) | (((qh[lane] >> 0) & 3) << 4);
                    const int32_t q2 =
                        (ql[lane + 32] & 0x0F) | (((qh[lane] >> 2) & 3) << 4);
                    const int32_t q3 =
                        (ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4);
                    const int32_t q4 =
                        (ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4);

                    const int32_t b4 = ib * 4;
                    acc[r][0] = fmaf(d * static_cast<float>(sc[is + 0]) *
                                         static_cast<float>(q1 - 32),
                                     xv[b4 + 0], acc[r][0]);
                    acc[r][1] = fmaf(d * static_cast<float>(sc[is + 2]) *
                                         static_cast<float>(q2 - 32),
                                     xv[b4 + 1], acc[r][1]);
                    acc[r][2] = fmaf(d * static_cast<float>(sc[is + 4]) *
                                         static_cast<float>(q3 - 32),
                                     xv[b4 + 2], acc[r][2]);
                    acc[r][3] = fmaf(d * static_cast<float>(sc[is + 6]) *
                                         static_cast<float>(q4 - 32),
                                     xv[b4 + 3], acc[r][3]);
                }
            }
        }
    }

    // 每个 warp 先把自己的 R 路结果在 warp 内归约，再由前 R 个线程跨 warp 汇总
    __shared__ float sred[WPR * R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        float a = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) sred[warp * R + r] = a;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
#pragma unroll
        for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + threadIdx.x];
        y[row0 + threadIdx.x] = s;
    }
}

// Q5_K 版：块内 8 个 32 元素子块各有独立的 6-bit d 与 6-bit m，
// 值 = d_sub*q - m_sub*dmin。lane 负责每个 64 元素组里的 l 与 l+32。
template <int32_t WPR, int32_t R>
__global__ __launch_bounds__(32 * WPR) void gemv_q5k_tile(
    const BlockQ5K* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    const BlockQ5K* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * kQKBlockElems;
        float xv[8];
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[k] = __ldg(xb + lane + k * 32);
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[4 + k] = __ldg(xb + 128 + lane + k * 32);

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ5K& blk = rowp[r][bi];
                const float d = h2f(blk.d);
                const float dmin = h2f(blk.dmin);
#pragma unroll
                for (int32_t g = 0; g < 4; ++g) {
                    // 每个 g 对应 qs 的 32 字节与 qh 的 2 个 bit
                    int sc1, m1, sc2, m2;
                    get_scale_min_k4(2 * g + 0, blk.scales, &sc1, &m1);
                    get_scale_min_k4(2 * g + 1, blk.scales, &sc2, &m2);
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

                    acc[r][(2 * g) & 3] =
                        fmaf(v1, xv[2 * g + 0], acc[r][(2 * g) & 3]);
                    acc[r][(2 * g + 1) & 3] =
                        fmaf(v2, xv[2 * g + 1], acc[r][(2 * g + 1) & 3]);
                }
            }
        }
    }

    __shared__ float sred[WPR * R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        float a = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) sred[warp * R + r] = a;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
#pragma unroll
        for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + threadIdx.x];
        y[row0 + threadIdx.x] = s;
    }
}


__global__ void dequant_q6k_row_kernel(const BlockQ6K* __restrict__ src,
                                       float* __restrict__ dst, int32_t n_cols) {
    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockQ6K& blk = src[bi];
    const float d = h2f(blk.d);
    float* y = dst + static_cast<int64_t>(bi) * kQKBlockElems;

    for (int32_t i = threadIdx.x; i < 256; i += blockDim.x) {
        const int32_t ib = i / 128;
        const int32_t r = i % 128;
        const uint8_t* ql = blk.ql + ib * 64;
        const uint8_t* qh = blk.qh + ib * 32;
        const int8_t* sc = blk.scales + ib * 8;

    // (see git history for original comment)
        int32_t q;
        int32_t is;
        if (r < 32) {
            is = (r >> 4) + 0;
            q = (ql[r] & 0x0F) | (((qh[r] >> 0) & 3) << 4);
        } else if (r < 64) {
            is = ((r - 32) >> 4) + 2;
            q = (ql[r - 32 + 32] & 0x0F) | (((qh[r - 32] >> 2) & 3) << 4);
        } else if (r < 96) {
            is = ((r - 64) >> 4) + 4;
            q = (ql[r - 64] >> 4) | (((qh[r - 64] >> 4) & 3) << 4);
        } else {
            is = ((r - 96) >> 4) + 6;
            q = (ql[r - 96 + 32] >> 4) | (((qh[r - 96] >> 6) & 3) << 4);
        }
        y[i] = d * static_cast<float>(sc[is]) * static_cast<float>(q - 32);
    }
}

__global__ void dequant_q5k_row_kernel(const BlockQ5K* __restrict__ src,
                                       float* __restrict__ dst, int32_t n_cols) {
    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockQ5K& blk = src[bi];
    const float d = h2f(blk.d);
    const float dmin = h2f(blk.dmin);
    float* y = dst + static_cast<int64_t>(bi) * kQKBlockElems;

    // (see git history for original comment)
    const int32_t groups = 8;
    if (threadIdx.x >= groups) return;
    const int32_t g = threadIdx.x;

    int sc, m;
    get_scale_min_k4(g, blk.scales, &sc, &m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = dmin * static_cast<float>(m);
    const uint8_t bit = static_cast<uint8_t>(1u << g);
    const uint8_t* ql = blk.qs + (g / 2) * 32;
    const bool high = (g % 2) != 0;

    for (int32_t l = 0; l < 32; ++l) {
        const int32_t hi = (blk.qh[l] & bit) ? 16 : 0;
        const int32_t q = high ? ((ql[l] >> 4) + hi) : ((ql[l] & 0x0F) + hi);
        y[g * 32 + l] = d1 * static_cast<float>(q) - m1;
    }
}


}  // namespace




cudaError_t gemv_q6k(const BlockQ6K* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;
    const int32_t nblk = n_cols / kQKBlockElems;

    // (WPR, R) 选型来自 tools/diag_gemv_bench.cu --sweep 的实测网格
    // （Q6_K，单位 GB/s，同一张卡、同一份权重）：
    //   wo_b  nblk=32, 5120 行 : w4r1 199.8  w8r2 198.4  w4r2 197.8  w8r1 191.7
    //                            w2r1 190.9  w2r2 185.1  w16r1 162.2  w1r1 124.3
    //   wq_b  nblk=5,  32768 行: w2r2 194.1  w2r1 185.3  w4r1 143.3  w1r1 134.5
    //                            w4r2 161.5  w8r1 108.8
    //   wq_a  nblk=20, 1280 行 : w4r1 166.9  w4r2 158.1  w2r1 156.3  w1r1 102.9
    //   wkv   nblk=20, 512 行  : w4r1 107.9  w4r4  92.4  w2r1  91.6  w8r1  53.1
    //
    // 结论：nblk<=8 时一个 warp 只能分到 1~4 个块，再往上加 warp 是空转，
    // 反而要靠 R=2 让 x 复用、并让每个 warp 有 2~3 块活；nblk 大于 8 后
    // 4 warp/行最稳（wq_b 那个 32768 行的形状是例外，见上面第二行）。
    if (nblk <= 8) {
        const int32_t blocks = (n_rows + 1) / 2;
        gemv_q6k_tile<2, 2><<<blocks, 64, 0, stream>>>(weights, x, y, n_rows,
                                                      n_cols);
    } else {
        gemv_q6k_tile<4, 1><<<n_rows, 128, 0, stream>>>(weights, x, y, n_rows,
                                                       n_cols);
    }
    return cudaGetLastError();
}

cudaError_t gemv_q5k(const BlockQ5K* weights, const float* x, float* y,
                     int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;
    const int32_t nblk = n_cols / kQKBlockElems;

    // Q5_K 实测（wo_b nblk=32, 5120 行, GB/s）：
    //   w2r1 147.2  w4r1 146.2  w4r2 138.6  w8r2 133.2  w8r1 129.0  w1r1 111.6
    // Q5_K 每块只读 176 字节、每 lane 也是 8 个元素，但比 Q6_K 多 8 次
    // get_scale_min_k4（12 字节 scales 里要拼出 8 组 d/m），所以 4 warp 分摊
    // 不再有收益，2 warp/行最稳。
    if (nblk <= 8) {
        // 小 nblk（例如 wo_a 的 n_cols=1024 -> nblk=4）这里实测只有 10.6 GB/s，
        // 而 wo_b（nblk=32）用同族 kernel 能到 111 GB/s。差 10 倍。
        // <2,2> 下每个 warp 只摊到 2 个块，并行度不够，所以做成可配来试。
        // 模板是 <WPR, R>（WPR 在前）。DSV41_Q5K_SMALL=w2r2(默认)/w4r1/w4r2/w8r1/w8r2
        static const int32_t kCfg = [] {
            const char* v = std::getenv("DSV41_Q5K_SMALL");
            if (v == nullptr) return 0;
            if (v[0] == 'w' && v[2] == 'r') {
                const int32_t w = v[1] - '0';
                const int32_t r = v[3] - '0';
                if (w == 4 && r == 1) return 1;
                if (w == 4 && r == 2) return 2;
                if (w == 8 && r == 1) return 3;
                if (w == 8 && r == 2) return 4;
            }
            return 0;
        }();
        switch (kCfg) {
            case 1:
                gemv_q5k_tile<4, 1><<<n_rows, 128, 0, stream>>>(
                    weights, x, y, n_rows, n_cols);
                break;
            case 2:
                gemv_q5k_tile<4, 2><<<(n_rows + 1) / 2, 128, 0, stream>>>(
                    weights, x, y, n_rows, n_cols);
                break;
            case 3:
                gemv_q5k_tile<8, 1><<<n_rows, 256, 0, stream>>>(
                    weights, x, y, n_rows, n_cols);
                break;
            case 4:
                gemv_q5k_tile<8, 2><<<(n_rows + 1) / 2, 256, 0, stream>>>(
                    weights, x, y, n_rows, n_cols);
                break;
            default: {
                const int32_t blocks = (n_rows + 1) / 2;
                gemv_q5k_tile<2, 2><<<blocks, 64, 0, stream>>>(
                    weights, x, y, n_rows, n_cols);
                break;
            }
        }
    } else {
        gemv_q5k_tile<2, 1><<<n_rows, 64, 0, stream>>>(weights, x, y, n_rows,
                                                      n_cols);
    }
    return cudaGetLastError();
}


cudaError_t dequant_q6k_row(const BlockQ6K* src, float* dst, int32_t n_cols,
                            cudaStream_t stream) {
    if (!src || !dst || n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;
    dequant_q6k_row_kernel<<<n_cols / kQKBlockElems, 256, 0, stream>>>(src, dst,
                                                                      n_cols);
    return cudaGetLastError();
}

cudaError_t dequant_q5k_row(const BlockQ5K* src, float* dst, int32_t n_cols,
                            cudaStream_t stream) {
    if (!src || !dst || n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;
    // (see git history for original comment)
    dequant_q5k_row_kernel<<<n_cols / kQKBlockElems, 8, 0, stream>>>(src, dst,
                                                                    n_cols);
    return cudaGetLastError();
}

}  // namespace cuda

}  // namespace dsv41
