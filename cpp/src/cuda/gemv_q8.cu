// ============================================================================
//
//
//
// ============================================================================
#include "cuda/gemv_q8.cuh"

namespace dsv41 {
namespace cuda {

namespace {

__device__ __forceinline__ float q8_h2f(uint16_t h) {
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

constexpr int32_t kQ8BlockElems = 32;

// ---------------------------------------------------------------------------
// Q8_0 tile kernel：一个 block 处理 R 行，每行由 WPR 个 warp 分摊。
//
// Q8_0 一个块只有 32 个元素（34 字节），所以一个 warp 正好覆盖一整块，
// lane 负责块内第 lane 个元素 → qs[lane] 在 warp 内是连续 32 字节，
// 恰好一个 32B sector。每次迭代的 4 个块两两独立，用来填满 4 路累加器。
//
// 三个改动（实测见 tools/diag_gemv_bench.cu）：
//   1) 累加器 double → float×4。GA106 的 FP64 吞吐只有 FP32 的 1/64，
//      旧实现内层每个元素都是 double 乘加，等于自降 64 倍。
//      （iq1s.cu 早先也是这个坑，改 float 后专家部分快 41%。）
//   2) 一个块 1 个 MAC/lane，一条循环一次只装 32B 权重 → 循环开销与
//      访存指令占比过高。改成一次展开 4 个块（4 个独立累加器），
//      循环开销摊薄 4 倍。
//   3) 行数 R / warp 数 WPR 参数化：bprow 小时靠 R 复用 x。
// ---------------------------------------------------------------------------
template <int32_t WPR, int32_t R>
__global__ __launch_bounds__(32 * WPR) void gemv_q8_0_tile(
    const BlockQ8_0G* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nb = n_cols / kQ8BlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    const BlockQ8_0G* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nb;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    int32_t bi = warp;
    // 每次吃 4 个块：4 条独立的 load 链 + 4 个独立累加器
    for (; bi + 3 * WPR < nb; bi += 4 * WPR) {
        const float x0 = __ldg(x + static_cast<int64_t>(bi) * kQ8BlockElems + lane);
        const float x1 =
            __ldg(x + static_cast<int64_t>(bi + WPR) * kQ8BlockElems + lane);
        const float x2 =
            __ldg(x + static_cast<int64_t>(bi + 2 * WPR) * kQ8BlockElems + lane);
        const float x3 =
            __ldg(x + static_cast<int64_t>(bi + 3 * WPR) * kQ8BlockElems + lane);
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ8_0G& b0 = rowp[r][bi];
                const BlockQ8_0G& b1 = rowp[r][bi + WPR];
                const BlockQ8_0G& b2 = rowp[r][bi + 2 * WPR];
                const BlockQ8_0G& b3 = rowp[r][bi + 3 * WPR];
                acc[r][0] = fmaf(q8_h2f(b0.d) * static_cast<float>(b0.qs[lane]),
                                 x0, acc[r][0]);
                acc[r][1] = fmaf(q8_h2f(b1.d) * static_cast<float>(b1.qs[lane]),
                                 x1, acc[r][1]);
                acc[r][2] = fmaf(q8_h2f(b2.d) * static_cast<float>(b2.qs[lane]),
                                 x2, acc[r][2]);
                acc[r][3] = fmaf(q8_h2f(b3.d) * static_cast<float>(b3.qs[lane]),
                                 x3, acc[r][3]);
            }
        }
    }
    // 尾巴：不足 4 个块的走单块，仍然落在 4 路累加器里轮转
    int32_t tail = 0;
    for (; bi < nb; bi += WPR) {
        const float xv = __ldg(x + static_cast<int64_t>(bi) * kQ8BlockElems + lane);
        const int32_t a = tail & 3;
        ++tail;
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ8_0G& b = rowp[r][bi];
                // a 依赖运行期，这里只能合并到 acc[r][0..3] 的一个动态下标上；
                // 为避免动态下标落进 local memory，改成 4 路分支
                const float v = q8_h2f(b.d) * static_cast<float>(b.qs[lane]);
                switch (a) {
                    case 0: acc[r][0] = fmaf(v, xv, acc[r][0]); break;
                    case 1: acc[r][1] = fmaf(v, xv, acc[r][1]); break;
                    case 2: acc[r][2] = fmaf(v, xv, acc[r][2]); break;
                    default: acc[r][3] = fmaf(v, xv, acc[r][3]); break;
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


}  // namespace

cudaError_t gemv_q8_0(const BlockQ8_0G* weights, const float* x, float* y,
                      int32_t n_rows, int32_t n_cols, cudaStream_t stream) {
    if (!weights || !x || !y || n_rows <= 0 || n_cols <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_cols % kQ8BlockElems != 0) return cudaErrorInvalidValue;

    const int32_t nb = n_cols / kQ8BlockElems;

    // (WPR, R) 选型来自 tools/diag_gemv_bench.cu --sweep 的实测网格（GB/s）：
    //   wo_b 形状 5120x8192, nb=256 : w8r1 87.2  w4r1 84.1  w16r1 83.2  w2r1 69.0
    //                                 w2r2 80.0  w1r1 53.5
    //   wq_b 形状 32768x1280, nb=40 : w2r2 82.9  w4r1 80.6  w2r1 72.2  w4r1 80.6
    //                                 w8r1 71.5  w1r1 55.3
    // Q8_0 每块只搬 34 字节，是「指令/延迟受限」而不是带宽受限
    // （同缓冲区对齐 float4 读能到 400+ GB/s，这里最好只有 87），
    // 所以块多的形状用 8 warp 把并行度顶上去，块少的形状靠 R 复用 x。
    if (nb >= 128) {
        gemv_q8_0_tile<8, 1><<<n_rows, 256, 0, stream>>>(weights, x, y, n_rows,
                                                        n_cols);
    } else {
        const int32_t blocks = (n_rows + 1) / 2;
        gemv_q8_0_tile<2, 2><<<blocks, 64, 0, stream>>>(weights, x, y, n_rows,
                                                       n_cols);
    }
    return cudaGetLastError();
}

}  // namespace cuda
}  // namespace dsv41
