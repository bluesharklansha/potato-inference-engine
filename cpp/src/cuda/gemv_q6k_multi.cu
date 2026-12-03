// ============================================================================
//
//
//
//
//
// ============================================================================
#include <cuda_runtime.h>

#include "cuda/gemv_qk.cuh"

namespace dsv41 {
namespace cuda {

namespace {

constexpr int32_t kMultiQ6 = 4;

// fp16 -> fp32，手写位操作。
//
// BlockQ6K.d 是 uint16_t 而不是 __half，
// __half2float 需要 <cuda_fp16.h> 且类型不匹配。
// 这段与 gemv_qk.cu 里的 h2f 完全一致，保证数值相同。
__device__ __forceinline__ float q6_h2f(uint16_t h) {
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

__global__ void gemv_q6k_multi_kernel(const BlockQ6K* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, int32_t n_rows,
                                      int32_t n_cols) {
    const int32_t row0 = blockIdx.x * kMultiQ6;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kQKBlockElems;
    const int32_t nrow_here = min(kMultiQ6, n_rows - row0);

    const BlockQ6K* rowp[kMultiQ6];
#pragma unroll
    for (int32_t k = 0; k < kMultiQ6; ++k) {
        const int32_t r = row0 + (k < nrow_here ? k : 0);
        rowp[k] = w + static_cast<int64_t>(r) * nblk;
    }

    float acc[kMultiQ6];
#pragma unroll
    for (int32_t k = 0; k < kMultiQ6; ++k) acc[k] = 0.0f;

    for (int32_t bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const float* xb = x + static_cast<int64_t>(bi) * kQKBlockElems;

#pragma unroll
        for (int32_t k = 0; k < kMultiQ6; ++k) {
            if (k >= nrow_here) break;
            const BlockQ6K& blk = rowp[k][bi];
            const float d = q6_h2f(blk.d);

            // 逐项乘 d，累加次序与原 kernel 完全相同。
            //
            // 原来写成「先累加 s 再乘 d」看起来省一次乘法，
            // 但那样每项都少乘一次 d，浮点结果与旧路径不再逐位一致
            // （实测相对误差从 2e-5 升到 1.7e-4）。
#pragma unroll
            for (int32_t ib = 0; ib < 2; ++ib) {
                const uint8_t* ql = blk.ql + ib * 64;
                const uint8_t* qh = blk.qh + ib * 32;
                const int8_t* sc = blk.scales + ib * 8;
                const float* xbase = xb + ib * 128;

#pragma unroll
                for (int32_t l = 0; l < 32; ++l) {
                    const int32_t is = l >> 4;
                    const int32_t q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                    const int32_t q2 =
                        (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                    const int32_t q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    const int32_t q4 =
                        (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);

                    acc[k] += d * static_cast<float>(sc[is + 0]) *
                              static_cast<float>(q1 - 32) * xbase[l + 0];
                    acc[k] += d * static_cast<float>(sc[is + 2]) *
                              static_cast<float>(q2 - 32) * xbase[l + 32];
                    acc[k] += d * static_cast<float>(sc[is + 4]) *
                              static_cast<float>(q3 - 32) * xbase[l + 64];
                    acc[k] += d * static_cast<float>(sc[is + 6]) *
                              static_cast<float>(q4 - 32) * xbase[l + 96];
                }
            }
        }
    }

    __shared__ float sdata[kMultiQ6][128];   // = blockDim.x
#pragma unroll
    for (int32_t k = 0; k < kMultiQ6; ++k) sdata[k][threadIdx.x] = acc[k];
    __syncthreads();

    for (int32_t st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
#pragma unroll
            for (int32_t k = 0; k < kMultiQ6; ++k) {
                sdata[k][threadIdx.x] += sdata[k][threadIdx.x + st];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int32_t k = 0; k < kMultiQ6; ++k) {
            if (k < nrow_here) y[row0 + k] = sdata[k][0];
        }
    }
}

}  // namespace

cudaError_t gemv_q6k_multi(const BlockQ6K* weights, const float* x, float* y,
                           int32_t n_rows, int32_t n_cols,
                           cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQKBlockElems != 0) return cudaErrorInvalidValue;

    const int32_t blocks = (n_rows + kMultiQ6 - 1) / kMultiQ6;

    // 线程数随 nblk 自适应。
    //
    // 固定 128 时，nblk 小（expert down 的 nblk=9）只有 9 个线程有活，
    // 线程利用率 7%，比旧的 warp kernel（30%）还差，
    // 实测带宽从 7.57 掉到 5.37 GB/s。
    //
    // 取 2^n 覆盖 nblk，最少 32（一个 warp），最多 128。
    const int32_t nblk = n_cols / kQKBlockElems;
    int32_t threads = 32;
    while (threads < nblk && threads < 128) threads <<= 1;

    gemv_q6k_multi_kernel<<<blocks, threads, 0, stream>>>(weights, x, y,
                                                          n_rows, n_cols);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
