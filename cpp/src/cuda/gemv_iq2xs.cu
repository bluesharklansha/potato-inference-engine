// ============================================================================
// gemv_iq2xs.cu —— IQ2_XS / IQ2_S / IQ3_XXS 的 GEMV（MoE 专家 gate/up/down）
//
// 数值真值：cpp/src/dequant.cpp 的 dequant_iq2_xs / dequant_iq2_s /
// dequant_iq3_xxs（逐行照 ggml-quants.c），网格表由 ggml-common.h 展开。
//
// 线程 → 元素映射（三套布局共用）：
//   一个 block 算一行；行内「8 个权重」为一组，共 nblk*32 组；
//   线程 t 处理组 t, t+256, t+512, ...
//   → warp 内 32 个 lane 正好覆盖一个 256 权重的块（32 组 × 8），
//     一次读全 64 字节 qs（IQ2_XS 的 uint16 索引连续），x 也是连续 8 float。
//
// 为什么不做成「一个线程一个块」（gemv_iq2_xxs 就是这样）：
//   n_cols=5120 时 nblk=20，只有 20 个线程有活，一个 block 256 线程里
//   236 个空转。按「组」切能让 160 个线程有活，且访存合并。
//
// 累加：每线程 4 个 float 累加器（GA106 的 FP64 是 FP32 的 1/64，不能用
// double），最后块内归约。相对误差实测见 tools/test_iq2xs_gpu.cpp。
// ============================================================================
#include "cuda/gemv_iq2xs.cuh"

#include "iq_grids_cuda.cuh"   // kSignsIQ2XSCuda（IQ2_XS / IQ3_XXS 共用）

namespace dsv41 {
namespace cuda {

namespace {

// 512×8（IQ2_XS）+ 1024×8（IQ2_S）+ 256×4（IQ3_XXS）。
// 放在匿名 namespace 里 → 每个 TU 一份内部链接的 __device__ 数组，
// 与其它 TU 的同名表互不干扰（nvcc 非 RDC 下本来就是每 TU 一份）。
#include "gemv_iq2xs_grids.inc"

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

/// 块内归约（blockDim 固定 256）
__device__ __forceinline__ float block_sum(float v, float* sdata) {
    sdata[threadIdx.x] = v;
    __syncthreads();
    for (int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    return sdata[0];
}

// ---------------------------------------------------------------------------
// IQ2_XS
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void gemv_iq2_xs_kernel(
    const BlockIQ2XS* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const int32_t nblk = n_cols / kIQ2XSBlockElems;
    const BlockIQ2XS* rowp = w + static_cast<int64_t>(row) * nblk;
    const int32_t ngroups = nblk * 32;   // 每组 8 个权重

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const int32_t bi = g >> 5;         // 块号
        const int32_t sub = g & 31;        // 块内第几组（每组 8 权重）
        const int32_t ib32 = sub >> 2;     // 32 权重一档 scale
        const int32_t l = sub & 3;

        const BlockIQ2XS& blk = rowp[bi];
        const float d = h2f(blk.d);
        const uint8_t sc = blk.scales[ib32];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 0x0F)
                                   : static_cast<uint8_t>(sc >> 4);
        const float db = d * (0.5f + static_cast<float>(nib)) * 0.25f;

        // ggml: q = qs[4*ib32 + l]（uint16，小端）
        const int32_t qo = (ib32 * 4 + l) * 2;
        const uint16_t q = static_cast<uint16_t>(
            static_cast<uint16_t>(blk.qs[qo]) |
            (static_cast<uint16_t>(blk.qs[qo + 1]) << 8));
        const int32_t gi = q & 511;
        const uint8_t signs = __ldg(&kSignsIQ2XSCuda[q >> 9]);
        // 8 字节网格一次 64-bit 载入（表 alignas(16)、行 8B 对齐）；
        // 原来 8 次 1 字节 __ldg，数值/顺序完全不变。
        const uint64_t g64 = __ldg(reinterpret_cast<const uint64_t*>(
            &kIQ2XSGridCuda[gi][0]));

        const float* xg = x + static_cast<int64_t>(bi) * kIQ2XSBlockElems +
                          sub * 8;
        const float s0 = (signs & 1u) ? -db : db;
        const float s1 = (signs & 2u) ? -db : db;
        const float s2 = (signs & 4u) ? -db : db;
        const float s3 = (signs & 8u) ? -db : db;
        const float s4 = (signs & 16u) ? -db : db;
        const float s5 = (signs & 32u) ? -db : db;
        const float s6 = (signs & 64u) ? -db : db;
        const float s7 = (signs & 128u) ? -db : db;

        acc0 = fmaf(s0 * static_cast<float>(static_cast<uint8_t>(g64 >> 0)),
                    xg[0], acc0);
        acc1 = fmaf(s1 * static_cast<float>(static_cast<uint8_t>(g64 >> 8)),
                    xg[1], acc1);
        acc2 = fmaf(s2 * static_cast<float>(static_cast<uint8_t>(g64 >> 16)),
                    xg[2], acc2);
        acc3 = fmaf(s3 * static_cast<float>(static_cast<uint8_t>(g64 >> 24)),
                    xg[3], acc3);
        acc0 = fmaf(s4 * static_cast<float>(static_cast<uint8_t>(g64 >> 32)),
                    xg[4], acc0);
        acc1 = fmaf(s5 * static_cast<float>(static_cast<uint8_t>(g64 >> 40)),
                    xg[5], acc1);
        acc2 = fmaf(s6 * static_cast<float>(static_cast<uint8_t>(g64 >> 48)),
                    xg[6], acc2);
        acc3 = fmaf(s7 * static_cast<float>(static_cast<uint8_t>(g64 >> 56)),
                    xg[7], acc3);
    }

    __shared__ float sdata[256];
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    const float total = block_sum(acc, sdata);
    if (threadIdx.x == 0) y[row] = total;
}

__global__ void dequant_iq2_xs_kernel(const BlockIQ2XS* __restrict__ src,
                                      float* __restrict__ dst,
                                      int32_t n_cols) {
    const int32_t nblk = n_cols / kIQ2XSBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockIQ2XS& blk = src[bi];
    const float d = h2f(blk.d);
    float* yb = dst + static_cast<int64_t>(bi) * kIQ2XSBlockElems;

    for (int32_t sub = threadIdx.x; sub < 32; sub += blockDim.x) {
        const int32_t ib32 = sub >> 2;
        const int32_t l = sub & 3;
        const uint8_t sc = blk.scales[ib32];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 0x0F)
                                   : static_cast<uint8_t>(sc >> 4);
        const float db = d * (0.5f + static_cast<float>(nib)) * 0.25f;
        const int32_t qo = (ib32 * 4 + l) * 2;
        const uint16_t q = static_cast<uint16_t>(
            static_cast<uint16_t>(blk.qs[qo]) |
            (static_cast<uint16_t>(blk.qs[qo + 1]) << 8));
        const uint8_t signs = __ldg(&kSignsIQ2XSCuda[q >> 9]);
        const uint8_t* gp = &kIQ2XSGridCuda[q & 511][0];
        float* y = yb + sub * 8;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const float sgn = (signs & (1u << j)) ? -1.0f : 1.0f;
            y[j] = db * static_cast<float>(__ldg(gp + j)) * sgn;
        }
    }
}

// ---------------------------------------------------------------------------
// IQ2_S
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void gemv_iq2_s_kernel(
    const BlockIQ2S* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const int32_t nblk = n_cols / kIQ2SBlockElems;
    const BlockIQ2S* rowp = w + static_cast<int64_t>(row) * nblk;
    const int32_t ngroups = nblk * 32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const int32_t bi = g >> 5;
        const int32_t sub = g & 31;
        const int32_t ib32 = sub >> 2;
        const int32_t l = sub & 3;

        const BlockIQ2S& blk = rowp[bi];
        const float d = h2f(blk.d);
        const uint8_t sc = blk.scales[ib32];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 0x0F)
                                   : static_cast<uint8_t>(sc >> 4);
        const float db = d * (0.5f + static_cast<float>(nib)) * 0.25f;

        // ggml dequantize_row_iq2_s：
        //   idx  = qs[4*ib32+l] | ((qh[ib32] << (8-2*l)) & 0x300)
        //   signs= qs[QK_K/8 + 4*ib32+l]（QK_K/8 = 32）
        const int32_t qi = ib32 * 4 + l;
        const int32_t idx =
            static_cast<int32_t>(blk.qs[qi]) |
            (static_cast<int32_t>((static_cast<int32_t>(blk.qh[ib32])
                                   << (8 - 2 * l)) &
                                  0x300));
        const uint8_t signs = blk.qs[32 + qi];
        const uint64_t g64 = __ldg(reinterpret_cast<const uint64_t*>(
            &kIQ2SGridCuda[idx][0]));

        const float* xg = x + static_cast<int64_t>(bi) * kIQ2SBlockElems +
                          sub * 8;
        const float s0 = (signs & 1u) ? -db : db;
        const float s1 = (signs & 2u) ? -db : db;
        const float s2 = (signs & 4u) ? -db : db;
        const float s3 = (signs & 8u) ? -db : db;
        const float s4 = (signs & 16u) ? -db : db;
        const float s5 = (signs & 32u) ? -db : db;
        const float s6 = (signs & 64u) ? -db : db;
        const float s7 = (signs & 128u) ? -db : db;

        acc0 = fmaf(s0 * static_cast<float>(static_cast<uint8_t>(g64 >> 0)),
                    xg[0], acc0);
        acc1 = fmaf(s1 * static_cast<float>(static_cast<uint8_t>(g64 >> 8)),
                    xg[1], acc1);
        acc2 = fmaf(s2 * static_cast<float>(static_cast<uint8_t>(g64 >> 16)),
                    xg[2], acc2);
        acc3 = fmaf(s3 * static_cast<float>(static_cast<uint8_t>(g64 >> 24)),
                    xg[3], acc3);
        acc0 = fmaf(s4 * static_cast<float>(static_cast<uint8_t>(g64 >> 32)),
                    xg[4], acc0);
        acc1 = fmaf(s5 * static_cast<float>(static_cast<uint8_t>(g64 >> 40)),
                    xg[5], acc1);
        acc2 = fmaf(s6 * static_cast<float>(static_cast<uint8_t>(g64 >> 48)),
                    xg[6], acc2);
        acc3 = fmaf(s7 * static_cast<float>(static_cast<uint8_t>(g64 >> 56)),
                    xg[7], acc3);
    }

    __shared__ float sdata[256];
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    const float total = block_sum(acc, sdata);
    if (threadIdx.x == 0) y[row] = total;
}

__global__ void dequant_iq2_s_kernel(const BlockIQ2S* __restrict__ src,
                                     float* __restrict__ dst, int32_t n_cols) {
    const int32_t nblk = n_cols / kIQ2SBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockIQ2S& blk = src[bi];
    const float d = h2f(blk.d);
    float* yb = dst + static_cast<int64_t>(bi) * kIQ2SBlockElems;

    for (int32_t sub = threadIdx.x; sub < 32; sub += blockDim.x) {
        const int32_t ib32 = sub >> 2;
        const int32_t l = sub & 3;
        const uint8_t sc = blk.scales[ib32];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 0x0F)
                                   : static_cast<uint8_t>(sc >> 4);
        const float db = d * (0.5f + static_cast<float>(nib)) * 0.25f;
        const int32_t qi = ib32 * 4 + l;
        const int32_t idx =
            static_cast<int32_t>(blk.qs[qi]) |
            (static_cast<int32_t>((static_cast<int32_t>(blk.qh[ib32])
                                   << (8 - 2 * l)) &
                                  0x300));
        const uint8_t signs = blk.qs[32 + qi];
        const uint8_t* gp = &kIQ2SGridCuda[idx][0];
        float* y = yb + sub * 8;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const float sgn = (signs & (1u << j)) ? -1.0f : 1.0f;
            y[j] = db * static_cast<float>(__ldg(gp + j)) * sgn;
        }
    }
}

// ---------------------------------------------------------------------------
// IQ3_XXS
//
// 每个「8 权重组」拆成两个 4 值网格：g1 管 j=0..3，g2 管 j=4..7，
// 符号位同样前 4 后 4（与 ggml dequantize_row_iq3_xxs 一致）。
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void gemv_iq3_xxs_kernel(
    const BlockIQ3XXS* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const int32_t nblk = n_cols / kIQ3XXSBlockElems;
    const BlockIQ3XXS* rowp = w + static_cast<int64_t>(row) * nblk;
    const int32_t ngroups = nblk * 32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const int32_t bi = g >> 5;
        const int32_t sub = g & 31;
        const int32_t ib32 = sub >> 2;
        const int32_t l = sub & 3;

        const BlockIQ3XXS& blk = rowp[bi];
        const float d = h2f(blk.d);
        // 后 32 字节：每 ib32 一个 uint32 = 4 个 7-bit 符号索引 + 4-bit scale
        const uint32_t aux32 =
            static_cast<uint32_t>(blk.qs[64 + 4 * ib32]) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 1]) << 8) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 2]) << 16) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t signs =
            __ldg(&kSignsIQ2XSCuda[(aux32 >> (7 * l)) & 127u]);

        const int32_t qo = ib32 * 8 + 2 * l;
        const uint32_t g1 = __ldg(reinterpret_cast<const uint32_t*>(
            &kIQ3XXSGridCuda[blk.qs[qo]][0]));
        const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(
            &kIQ3XXSGridCuda[blk.qs[qo + 1]][0]));

        const float* xg = x + static_cast<int64_t>(bi) * kIQ3XXSBlockElems +
                          sub * 8;
        const float s0 = (signs & 1u) ? -db : db;
        const float s1 = (signs & 2u) ? -db : db;
        const float s2 = (signs & 4u) ? -db : db;
        const float s3 = (signs & 8u) ? -db : db;
        const float s4 = (signs & 16u) ? -db : db;
        const float s5 = (signs & 32u) ? -db : db;
        const float s6 = (signs & 64u) ? -db : db;
        const float s7 = (signs & 128u) ? -db : db;

        acc0 = fmaf(s0 * static_cast<float>(static_cast<uint8_t>(g1 >> 0)),
                    xg[0], acc0);
        acc1 = fmaf(s1 * static_cast<float>(static_cast<uint8_t>(g1 >> 8)),
                    xg[1], acc1);
        acc2 = fmaf(s2 * static_cast<float>(static_cast<uint8_t>(g1 >> 16)),
                    xg[2], acc2);
        acc3 = fmaf(s3 * static_cast<float>(static_cast<uint8_t>(g1 >> 24)),
                    xg[3], acc3);
        acc0 = fmaf(s4 * static_cast<float>(static_cast<uint8_t>(g2 >> 0)),
                    xg[4], acc0);
        acc1 = fmaf(s5 * static_cast<float>(static_cast<uint8_t>(g2 >> 8)),
                    xg[5], acc1);
        acc2 = fmaf(s6 * static_cast<float>(static_cast<uint8_t>(g2 >> 16)),
                    xg[6], acc2);
        acc3 = fmaf(s7 * static_cast<float>(static_cast<uint8_t>(g2 >> 24)),
                    xg[7], acc3);
    }

    __shared__ float sdata[256];
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    const float total = block_sum(acc, sdata);
    if (threadIdx.x == 0) y[row] = total;
}

__global__ void dequant_iq3_xxs_kernel(const BlockIQ3XXS* __restrict__ src,
                                       float* __restrict__ dst,
                                       int32_t n_cols) {
    const int32_t nblk = n_cols / kIQ3XXSBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockIQ3XXS& blk = src[bi];
    const float d = h2f(blk.d);
    float* yb = dst + static_cast<int64_t>(bi) * kIQ3XXSBlockElems;

    for (int32_t sub = threadIdx.x; sub < 32; sub += blockDim.x) {
        const int32_t ib32 = sub >> 2;
        const int32_t l = sub & 3;
        const uint32_t aux32 =
            static_cast<uint32_t>(blk.qs[64 + 4 * ib32]) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 1]) << 8) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 2]) << 16) |
            (static_cast<uint32_t>(blk.qs[64 + 4 * ib32 + 3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t signs =
            __ldg(&kSignsIQ2XSCuda[(aux32 >> (7 * l)) & 127u]);
        const int32_t qo = ib32 * 8 + 2 * l;
        const uint8_t* gp1 = &kIQ3XXSGridCuda[blk.qs[qo]][0];
        const uint8_t* gp2 = &kIQ3XXSGridCuda[blk.qs[qo + 1]][0];
        float* y = yb + sub * 8;
        for (int32_t j = 0; j < 4; ++j) {
            const float n1 = (signs & (1u << j)) ? -1.0f : 1.0f;
            const float n2 = (signs & (1u << (j + 4))) ? -1.0f : 1.0f;
            y[j] = db * static_cast<float>(__ldg(gp1 + j)) * n1;
            y[j + 4] = db * static_cast<float>(__ldg(gp2 + j)) * n2;
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// host 侧启动器
//
// ★ 两个坑（本项目踩过）：
//   1. launch 前先 (void)cudaGetLastError() 清掉**线程级陈旧错误**，
//      否则返回的可能是上一次调用的错误。
//   2. 参数校验与 kernel 失败必须能区分：参数错误返回
//      cudaErrorInvalidValue，调用方打印出来是 "invalid argument"，
//      看起来像 launch 失败、实际是空指针 —— 这里统一用 set+get 的方式
//      保证返回的确实是本次 launch 的状态。
// ---------------------------------------------------------------------------

cudaError_t gemv_iq2_xs(const BlockIQ2XS* weights, const float* x, float* y,
                        int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (weights == nullptr || x == nullptr || y == nullptr || n_rows <= 0 ||
        n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kIQ2XSBlockElems != 0) return cudaErrorInvalidValue;
    (void)cudaGetLastError();
    gemv_iq2_xs_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows,
                                                   n_cols);
    return cudaGetLastError();
}

cudaError_t gemv_iq2_s(const BlockIQ2S* weights, const float* x, float* y,
                       int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (weights == nullptr || x == nullptr || y == nullptr || n_rows <= 0 ||
        n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kIQ2SBlockElems != 0) return cudaErrorInvalidValue;
    (void)cudaGetLastError();
    gemv_iq2_s_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows, n_cols);
    return cudaGetLastError();
}

cudaError_t gemv_iq3_xxs(const BlockIQ3XXS* weights, const float* x, float* y,
                         int32_t n_rows, int32_t n_cols,
                         cudaStream_t stream) {
    if (weights == nullptr || x == nullptr || y == nullptr || n_rows <= 0 ||
        n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kIQ3XXSBlockElems != 0) return cudaErrorInvalidValue;
    (void)cudaGetLastError();
    gemv_iq3_xxs_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows,
                                                    n_cols);
    return cudaGetLastError();
}

cudaError_t dequant_iq2_xs_row(const BlockIQ2XS* src, float* dst,
                               int32_t n_cols, cudaStream_t stream) {
    if (src == nullptr || dst == nullptr ||
        n_cols % kIQ2XSBlockElems != 0) {
        return cudaErrorInvalidValue;
    }
    (void)cudaGetLastError();
    dequant_iq2_xs_kernel<<<n_cols / kIQ2XSBlockElems, 32, 0, stream>>>(
        src, dst, n_cols);
    return cudaGetLastError();
}

cudaError_t dequant_iq2_s_row(const BlockIQ2S* src, float* dst, int32_t n_cols,
                              cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n_cols % kIQ2SBlockElems != 0) {
        return cudaErrorInvalidValue;
    }
    (void)cudaGetLastError();
    dequant_iq2_s_kernel<<<n_cols / kIQ2SBlockElems, 32, 0, stream>>>(src, dst,
                                                                     n_cols);
    return cudaGetLastError();
}

cudaError_t dequant_iq3_xxs_row(const BlockIQ3XXS* src, float* dst,
                                int32_t n_cols, cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n_cols % kIQ3XXSBlockElems != 0) {
        return cudaErrorInvalidValue;
    }
    (void)cudaGetLastError();
    dequant_iq3_xxs_kernel<<<n_cols / kIQ3XXSBlockElems, 32, 0, stream>>>(
        src, dst, n_cols);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
