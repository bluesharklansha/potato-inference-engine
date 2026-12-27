// ============================================================================
// gemv_iq2.cu
// ============================================================================
#include "cuda/gemv_iq2.cuh"
#include "iq_grids_cuda.cuh"
#include <cstdlib>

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

// 真实的 IQ2_XXS 网格要用 256 项（kIQ2XXSGridCuda），
// 旧的 kQuadGridDev[16][8] 只有 16 项且值域是 {-1,0,1}，
// 与官方（0..255 的无符号网格值 + ksigns 查表定符号）完全不等价。
// 见 iq_grids_cuda.cuh。


__global__ void gemv_iq2_xxs_kernel(const BlockIQ2XXS* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, int32_t n_rows,
                                    int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const int32_t nblk = n_cols / kIQ2XXSBlockElems;
    const BlockIQ2XXS* rowp = w + static_cast<int64_t>(row) * nblk;

    // 4 路 float 累加（原来是 double）。GA106 的 FP64 只有 FP32 的 1/64。
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int32_t bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const BlockIQ2XXS& blk = rowp[bi];
        const float d = h2f(blk.d);
        const float* xb = x + static_cast<int64_t>(bi) * kIQ2XXSBlockElems;
        // d 之后的 64 字节就是 ggml 的 uint16_t qs[32]
        const uint8_t* aux_bytes =
            reinterpret_cast<const uint8_t*>(&blk) + sizeof(uint16_t);

        // 32 组，每组 8 个权重
        for (int32_t g = 0; g < 32; ++g) {
            // 按 ggml dequantize_row_iq2_xxs：
            //   每 8 字节一组（g >> 2 是组号，g & 3 是组内第 l 个 grid）
            const int32_t ib32 = g >> 2;      // 0..7
            const int32_t l = g & 3;          // 0..3
            const uint8_t* aux8 = aux_bytes + ib32 * 8;
            // 手工拼小端 32 位（nvcc 没有 __builtin_memcpy；
            // 与下面 dequant kernel 的写法保持一致）
            const uint32_t aux32_1 =
                static_cast<uint32_t>(aux8[4]) |
                (static_cast<uint32_t>(aux8[5]) << 8) |
                (static_cast<uint32_t>(aux8[6]) << 16) |
                (static_cast<uint32_t>(aux8[7]) << 24);
            const float db =
                d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
            const int32_t gi = aux8[l];
            const uint8_t signs =
                __ldg(&kSignsIQ2XSCuda[(aux32_1 >> (7 * l)) & 127u]);

            const float* xg = xb + g * 8;
            for (int32_t i = 0; i < 8; ++i) {
                const float sgn = (signs & (1u << i)) ? -1.0f : 1.0f;
                const float w =
                    db * static_cast<float>(__ldg(&kIQ2XXSGridCuda[gi][i])) * sgn;
                const float xv = xg[i];
                switch (i & 3) {
                    case 0: acc0 = fmaf(w, xv, acc0); break;
                    case 1: acc1 = fmaf(w, xv, acc1); break;
                    case 2: acc2 = fmaf(w, xv, acc2); break;
                    default: acc3 = fmaf(w, xv, acc3); break;
                }
            }
        }
    }

        const float acc = (acc0 + acc1) + (acc2 + acc3);

    __shared__ float sdata[256];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = sdata[0];
}

// ---------------------------------------------------------------------------
// warp-per-row 版本
//
// 老 kernel 每个 block 用 256 线程，但只有 nblk 个线程有活干
// （gate/up: nblk=20，down: nblk=9），利用率 3~8%。
//
// 这里改成一行一个 warp，32 个 lane 各管 8 个权重 —— 32*8 = 256 = 一整块。
// 归约用 __shfl_down_sync，不再需要 shared memory 和 __syncthreads。
// ---------------------------------------------------------------------------
__global__ void gemv_iq2_xxs_warp_kernel(const BlockIQ2XXS* __restrict__ w,
                                         const float* __restrict__ x,
                                         float* __restrict__ y, int32_t n_rows,
                                         int32_t n_cols) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;

    const int32_t lane = threadIdx.x;                  // 0..31
    const int32_t nblk = n_cols / kIQ2XXSBlockElems;
    const BlockIQ2XXS* rowp = w + static_cast<int64_t>(row) * nblk;

    // lane j -> 第 j 组（8 个权重）。ib32 = j/4，l = j%4
    const int32_t ib32 = lane >> 2;
    const int32_t l = lane & 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int32_t bi = 0; bi < nblk; ++bi) {
        const BlockIQ2XXS& blk = rowp[bi];
        const float d = h2f(blk.d);
        const uint8_t* aux_bytes =
            reinterpret_cast<const uint8_t*>(&blk) + sizeof(uint16_t);
        // 4 个相邻 lane 读同一段 8 字节里的不同部分 -> 合并
        const uint8_t* aux8 = aux_bytes + ib32 * 8;
        const uint32_t aux32_1 =
            static_cast<uint32_t>(aux8[4]) |
            (static_cast<uint32_t>(aux8[5]) << 8) |
            (static_cast<uint32_t>(aux8[6]) << 16) |
            (static_cast<uint32_t>(aux8[7]) << 24);
        const float db =
            d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
        const int32_t gi = aux8[l];
        const uint8_t signs =
            __ldg(&kSignsIQ2XSCuda[(aux32_1 >> (7 * l)) & 127u]);

        const float* xg = x + static_cast<int64_t>(bi) * kIQ2XXSBlockElems +
                          lane * 8;
        // 8 字节网格一次 64-bit 载入（kIQ2XXSGridCuda alignas(16)，
        // 行 8B 对齐）；原来 8 次 1 字节 __ldg，数值/乘加顺序不变。
        const uint64_t g64 = __ldg(reinterpret_cast<const uint64_t*>(
            &kIQ2XXSGridCuda[gi][0]));
        const int32_t g0 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 0));
        const int32_t g1 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 8));
        const int32_t g2 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 16));
        const int32_t g3 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 24));
        const int32_t g4 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 32));
        const int32_t g5 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 40));
        const int32_t g6 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 48));
        const int32_t g7 = static_cast<int32_t>(static_cast<uint8_t>(g64 >> 56));

        // 符号是精确的 ±1，先乘再乘 db 与 db*grid*sign 逐位相同
        a0 = fmaf(db * static_cast<float>(g0) *
                      ((signs & 1u) ? -1.0f : 1.0f), xg[0], a0);
        a1 = fmaf(db * static_cast<float>(g1) *
                      ((signs & 2u) ? -1.0f : 1.0f), xg[1], a1);
        a2 = fmaf(db * static_cast<float>(g2) *
                      ((signs & 4u) ? -1.0f : 1.0f), xg[2], a2);
        a3 = fmaf(db * static_cast<float>(g3) *
                      ((signs & 8u) ? -1.0f : 1.0f), xg[3], a3);
        a4 = fmaf(db * static_cast<float>(g4) *
                      ((signs & 16u) ? -1.0f : 1.0f), xg[4], a4);
        a5 = fmaf(db * static_cast<float>(g5) *
                      ((signs & 32u) ? -1.0f : 1.0f), xg[5], a5);
        a6 = fmaf(db * static_cast<float>(g6) *
                      ((signs & 64u) ? -1.0f : 1.0f), xg[6], a6);
        a7 = fmaf(db * static_cast<float>(g7) *
                      ((signs & 128u) ? -1.0f : 1.0f), xg[7], a7);
    }

    float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    // warp 归约，5 次 shuffle
    for (int32_t off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

__global__ void dequant_iq2_xxs_kernel(const BlockIQ2XXS* __restrict__ src,
                                       float* __restrict__ dst,
                                       int32_t n_cols) {
    const int32_t nblk = n_cols / kIQ2XXSBlockElems;
    const int32_t bi = blockIdx.x;
    if (bi >= nblk) return;
    const BlockIQ2XXS& blk = src[bi];
    const float d = h2f(blk.d);
    float* y = dst + static_cast<int64_t>(bi) * kIQ2XXSBlockElems;

    // d 之后的 64 字节就是 ggml 的 uint16_t qs[32]
    const uint8_t* aux_bytes = reinterpret_cast<const uint8_t*>(&blk) + sizeof(uint16_t);

    for (int32_t g = threadIdx.x; g < 32; g += blockDim.x) {
        // 按 ggml dequantize_row_iq2_xxs
        const int32_t ib32 = g >> 2;      // 0..7
        const int32_t l = g & 3;          // 0..3
        const uint8_t* aux8 = aux_bytes + ib32 * 8;
        // 手工拼小端 32 位（nvcc 没有 __builtin_memcpy）
        const uint32_t aux32_1 =
            static_cast<uint32_t>(aux8[4]) |
            (static_cast<uint32_t>(aux8[5]) << 8) |
            (static_cast<uint32_t>(aux8[6]) << 16) |
            (static_cast<uint32_t>(aux8[7]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
        const int32_t gi = aux8[l];
        const uint8_t signs = __ldg(&kSignsIQ2XSCuda[(aux32_1 >> (7 * l)) & 127u]);
        for (int32_t i = 0; i < 8; ++i) {
            const float sgn = (signs & (1u << i)) ? -1.0f : 1.0f;
            y[g * 8 + i] = db * static_cast<float>(__ldg(&kIQ2XXSGridCuda[gi][i])) * sgn;
        }
    }
}

}  // namespace

cudaError_t gemv_iq2_xxs(const BlockIQ2XXS* weights, const float* x, float* y,
                         int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kIQ2XXSBlockElems != 0) return cudaErrorInvalidValue;
    // DSV41_GEMV_WARP=1 走 warp-per-row 版本（默认）
    static const bool kWarp = [] {
        const char* v = std::getenv("DSV41_GEMV_WARP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (kWarp) {
        gemv_iq2_xxs_warp_kernel<<<n_rows, 32, 0, stream>>>(
            weights, x, y, n_rows, n_cols);
        return cudaGetLastError();
    }
    gemv_iq2_xxs_kernel<<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows,
                                                    n_cols);
    return cudaGetLastError();
}

cudaError_t dequant_iq2_xxs_row(const BlockIQ2XXS* src, float* dst,
                                int32_t n_cols, cudaStream_t stream) {
    if (!src || !dst || n_cols % kIQ2XXSBlockElems != 0) {
        return cudaErrorInvalidValue;
    }
    dequant_iq2_xxs_kernel<<<n_cols / kIQ2XXSBlockElems, 32, 0, stream>>>(src,
                                                                         dst,
                                                                         n_cols);
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
