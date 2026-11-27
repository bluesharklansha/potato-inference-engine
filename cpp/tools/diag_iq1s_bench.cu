// ============================================================================
// diag_iq1s_bench.cu -- IQ1_S GEMV 独立基准 / (WPR,R) 选型 / 数值比对
//
// 为什么单独一份：IQ1_S 的两个真实形状（专家 gate 2304x5120、down 5120x2304）
// 都只有 2.25 MiB 权重，nblk = 20 / 9 都走 warp kernel（1 warp/行），
// 端到端里量到 0.94 ms/个 = 2.4 GB/s，而卡的理论带宽是 448 GB/s。
// 这个工具把形状钉死，做三件事：
//   1) 给旧 warp kernel 一个干净基线（ms / GB/s / 相对 448 GB/s 的百分比），
//      并同时量出「同样字节、同一块卡」的流式读上限，看天花板在哪；
//   2) 扫 tile kernel 的 (WPR, R) 网格（一个 block 处理 R 行、每行 WPR 个 warp）；
//   3) 逐元素比对：旧 kernel vs 新 kernel vs dequant+double 参考。
//
// 用法：
//   diag_iq1s_bench_cu                      # 两个形状的基线 + 引擎 dispatch
//   diag_iq1s_bench_cu --sweep              # 额外扫 (WPR,R)
//   diag_iq1s_bench_cu --verify             # 逐元素比对 + 参考校验
//   diag_iq1s_bench_cu --device 0 --iters 20 --rounds 5
//
// 报告口径（沿用 tools/diag_gemv_bench.cu）：
//   MiB  = 权重矩阵字节数；GB/s = MiB / ms；% = GB/s / 448
//
// 注意：本文件的字符串字面量必须是纯 ASCII（nvcc 13.3 对含中文的字面量报
// "missing closing quote"），中文只能出现在注释里。
// ============================================================================
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cuda/iq1s.cuh"
#include "iq_grids.hpp"

using namespace dsv41::cuda;

namespace {

constexpr double kPeakGBs = 448.0;   // CMP 40HX（GA106，8 GiB）官方带宽

// ---------------------------------------------------------------------------
// 基础工具（与 tools/diag_gemv_bench.cu 同实现，保证合成权重口径一致）
// ---------------------------------------------------------------------------
uint64_t g_rng = 0x243F6A8885A308D3ull;

uint32_t rnd32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return static_cast<uint32_t>(g_rng >> 32);
}

inline float rnd_unit() {  // [-1, 1)
    return static_cast<float>(static_cast<int32_t>(rnd32())) *
           (1.0f / 2147483648.0f);
}

float h2f_host(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (e == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (e == 31) {
        v = 1e30f;
    } else {
        const uint32_t bits = ((e - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

uint16_t f2h_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    if (e < 0) e = 0;
    if (e > 30) e = 30;
    const uint32_t m = (u >> 13) & 0x3FFu;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | m);
}

// 合成权重：字节随机，但 d 落在真实量级（IQ1_S 真实 d 约 0.008）
void fill_iq1s(uint8_t* p, size_t nblocks) {
    auto* b = reinterpret_cast<BlockIQ1S*>(p);
    for (size_t i = 0; i < nblocks; ++i) {
        for (int k = 0; k < 32; ++k) b[i].qs[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 8; ++k)
            b[i].scales[k] = static_cast<uint16_t>(rnd32());
        b[i].d = f2h_host(0.0078f);
    }
}

__device__ __forceinline__ float dh2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? __int_as_float(0x7FC00000) : __int_as_float(0x7F800000);
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        v = __uint_as_float(bits);
    }
    return sign ? -v : v;
}

// ---------------------------------------------------------------------------
// 用例：V4.1 的真实 IQ1_S 形状
// ---------------------------------------------------------------------------
struct Case {
    const char* name;
    int n_rows;
    int n_cols;
};

const Case kCases[] = {
    {"expert_gate_up", 2304, 5120},   // 240 次/token，nblk=20
    {"expert_down", 5120, 2304},      // 240 次/token，nblk=9
};

// ---------------------------------------------------------------------------
// 内存天花板探针
// ---------------------------------------------------------------------------
__global__ void nop_kernel() {}

__global__ void stream_read_kernel(const float4* __restrict__ src, long long n4,
                                   float* __restrict__ sink) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += stride) {
        const float4 v = __ldg(src + i);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const float s = (acc.x + acc.y) + (acc.z + acc.w);
    if (s == 1.2345678e30f) sink[0] = s;
}

// ---------------------------------------------------------------------------
// 旧实现（iq1s.cu 里当前 warp kernel 的逐字拷贝，作为基线/数值基准）
// 只把 grid 从 kIQ1SGridCuda 换成参数，内容与引擎完全一致。
// ---------------------------------------------------------------------------
namespace oldk {

__global__ void warp_kernel(const BlockIQ1S* __restrict__ W,
                            const float* __restrict__ x,
                            float* __restrict__ y, int n_rows, int n_cols,
                            const int8_t (*__restrict__ grid)[8]) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= n_rows) return;

    const int blocks_per_row = n_cols / kIQ1SBlockElems;
    const BlockIQ1S* wrow = W + static_cast<long long>(row) * blocks_per_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int within = lane & 31;
    const int grid_col = within & 7;
    const int l_of_within = within >> 3;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const BlockIQ1S& b = wrow[bi];
        const int base = bi * kIQ1SBlockElems;

        const float d = dh2f(b.d);
        const uint16_t* qh = b.scales;
        const uint8_t* qs = b.qs;

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint16_t q = qh[g];
            const int gidx = static_cast<int>(qs[g * 4 + l_of_within]) |
                             (static_cast<int>((q >> (3 * l_of_within)) & 7u) << 8);
            const float dl = d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
            const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;

            const float gg = static_cast<float>(__ldg(&grid[gidx][grid_col]));
            const float v = dl * (gg + dlt);
            const float xv = x[base + g * 32 + within];

            switch (g & 3) {
                case 0: acc0 = fmaf(v, xv, acc0); break;
                case 1: acc1 = fmaf(v, xv, acc1); break;
                case 2: acc2 = fmaf(v, xv, acc2); break;
                default: acc3 = fmaf(v, xv, acc3); break;
            }
        }
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

cudaError_t run(const BlockIQ1S* W, const float* x, float* y, int n_rows,
                int n_cols, const int8_t (*grid)[8], cudaStream_t s) {
    constexpr int kWarps = 4;
    const int blocks = (n_rows + kWarps - 1) / kWarps;
    warp_kernel<<<blocks, 32 * kWarps, 0, s>>>(W, x, y, n_rows, n_cols, grid);
    return cudaGetLastError();
}

}  // namespace oldk

// ---------------------------------------------------------------------------
// 候选：tile kernel（WPR 个 warp 分摊一行，每 block 处理 R 行）
//
// lane -> 元素映射沿用旧 kernel：lane 就是 32 元素组内的列号 within，
// 于是 grid_col = lane&7、l = lane>>3 对 lane 恒定；
// 每组 32 个元素的 x 在 warp 内连续（一条指令吃满 4 个 sector），
// xv[8] 只取一次，被 R 行复用。4 路累加器按 g&3 拆。
// ---------------------------------------------------------------------------
namespace cand {

template <int32_t WPR, int32_t R>
__global__ __launch_bounds__(32 * WPR) void tile_kernel(
    const BlockIQ1S* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols,
    const int8_t (*__restrict__ grid)[8]) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kIQ1SBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    const BlockIQ1S* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    const int32_t grid_col = lane & 7;
    const int32_t l_of = (lane & 31) >> 3;

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * kIQ1SBlockElems;
        float xv[8];
#pragma unroll
        for (int32_t g = 0; g < 8; ++g) xv[g] = __ldg(xb + g * 32 + lane);

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockIQ1S& b = rowp[r][bi];
                const float d = dh2f(b.d);
                const uint16_t* qh = b.scales;
                const uint8_t* qs = b.qs;
#pragma unroll
                for (int32_t g = 0; g < 8; ++g) {
                    const uint16_t q = qh[g];
                    const int32_t gidx =
                        static_cast<int32_t>(qs[g * 4 + l_of]) |
                        (static_cast<int32_t>((q >> (3 * l_of)) & 7u) << 8);
                    const float dl =
                        d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
                    const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;
                    const float gg =
                        static_cast<float>(__ldg(&grid[gidx][grid_col]));
                    acc[r][g & 3] =
                        fmaf(dl * (gg + dlt), xv[g], acc[r][g & 3]);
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

using RunFn = cudaError_t (*)(const BlockIQ1S*, const float*, float*, int, int,
                              const int8_t (*)[8], cudaStream_t);

template <int32_t WPR, int32_t R>
cudaError_t run(const BlockIQ1S* W, const float* x, float* y, int n_rows,
                int n_cols, const int8_t (*grid)[8], cudaStream_t s) {
    const int blocks = (n_rows + R - 1) / R;
    tile_kernel<WPR, R><<<blocks, 32 * WPR, 0, s>>>(W, x, y, n_rows, n_cols,
                                                    grid);
    return cudaGetLastError();
}

struct Variant {
    int wpr;
    int r;
    RunFn fn;
};

#define V(w, r) Variant{w, r, &cand::run<w, r>}
const Variant kVariants[] = {
    V(1, 1), V(1, 2), V(1, 4),
    V(2, 1), V(2, 2), V(2, 4),
    V(3, 1), V(3, 2), V(3, 4),
    V(4, 1), V(4, 2), V(4, 4),
    V(5, 1), V(5, 2), V(5, 4),
    V(6, 1), V(6, 2), V(6, 4),
    V(8, 1), V(8, 2), V(8, 4),
    V(10, 1), V(10, 2),
    V(20, 1),
};
#undef V

}  // namespace cand

// ---------------------------------------------------------------------------
// 成分拆解（--parts）：把一次 tile 迭代拆成三种访存 + FMA，逐项关掉看谁在限速。
//
// 动机：tile 移植只从 31.9 涨到 34.4 GB/s（+8%），而同样字节的流式读是 173 GB/s。
// 说明瓶颈不是「每行一个 warp」，而是每次迭代里的某类访存事务：
//   W = 权重（d / scales / qs，每块只有 50 B，靠 warp 内广播）
//   G = grid gather（kIQ1SGridCuda[gidx][col]，32 lane 落在最多 4 个不同 sector）
//   X = x 读（每组 32 个 float = 4 sector，R 行复用）
// 关掉某一项后 FMA 仍在、结果仍写回（防止被优化掉），所以差值就是该项的代价。
// ---------------------------------------------------------------------------
namespace parts {

constexpr int32_t kW = 1;
constexpr int32_t kG = 2;
constexpr int32_t kX = 4;

template <int32_t WPR, int32_t R, int32_t MODE>
__global__ __launch_bounds__(32 * WPR) void mode_kernel(
    const BlockIQ1S* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols,
    const int8_t (*__restrict__ grid)[8]) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kIQ1SBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    const BlockIQ1S* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    const int32_t grid_col = lane & 7;
    const int32_t l_of = (lane & 31) >> 3;

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * kIQ1SBlockElems;
        float xv[8];
        if constexpr ((MODE & kX) != 0) {
#pragma unroll
            for (int32_t g = 0; g < 8; ++g) xv[g] = __ldg(xb + g * 32 + lane);
        } else {
#pragma unroll
            for (int32_t g = 0; g < 8; ++g) xv[g] = 0.5f + g;
        }

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockIQ1S& b = rowp[r][bi];
                float d = 0.0078f;
                const uint16_t* qh = b.scales;
                const uint8_t* qs = b.qs;
                if constexpr ((MODE & kW) != 0) d = dh2f(b.d);
#pragma unroll
                for (int32_t g = 0; g < 8; ++g) {
                    uint16_t q;
                    int32_t gidx;
                    if constexpr ((MODE & kW) != 0) {
                        q = qh[g];
                        gidx = static_cast<int32_t>(qs[g * 4 + l_of]) |
                               (static_cast<int32_t>((q >> (3 * l_of)) & 7u) << 8);
                    } else {
                        q = static_cast<uint16_t>(lane * 13 + g * 7 + bi * 11 +
                                                  r * 3);
                        gidx = static_cast<int32_t>(
                            (static_cast<uint32_t>(lane) * 977u +
                             static_cast<uint32_t>(g) * 131u +
                             static_cast<uint32_t>(bi) * 37u +
                             static_cast<uint32_t>(r) * 17u) &
                            2047u);
                    }
                    const float dl = d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
                    const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;
                    float gg;
                    if constexpr ((MODE & kG) != 0) {
                        gg = static_cast<float>(__ldg(&grid[gidx][grid_col]));
                    } else {
                        gg = static_cast<float>(gidx & 1);
                    }
                    acc[r][g & 3] = fmaf(dl * (gg + dlt), xv[g], acc[r][g & 3]);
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

using RunFn = cudaError_t (*)(const BlockIQ1S*, const float*, float*, int, int,
                              const int8_t (*)[8], cudaStream_t);

template <int32_t MODE>
cudaError_t run(const BlockIQ1S* W, const float* x, float* y, int n_rows,
                int n_cols, const int8_t (*grid)[8], cudaStream_t s) {
    constexpr int32_t WPR = 4, R = 2;
    const int blocks = (n_rows + R - 1) / R;
    mode_kernel<WPR, R, MODE><<<blocks, 32 * WPR, 0, s>>>(W, x, y, n_rows,
                                                          n_cols, grid);
    return cudaGetLastError();
}

struct PVariant {
    const char* name;
    RunFn fn;
};

const PVariant kModes[] = {
    {"full  W+G+X", &run<kW | kG | kX>},
    {"no grid  W+X", &run<kW | kX>},
    {"no w     G+X", &run<kG | kX>},
    {"x only    X", &run<kX>},
    {"grid only G", &run<kG>},
    {"w only    W", &run<kW>},
};

}  // namespace parts

// ---------------------------------------------------------------------------
// 候选 2：换 lane 映射 —— lane = g*4 + l，一个 lane 拥有「某组某子组」的 8 个
// 连续元素（块内 256 元素刚好 32 lane × 8）。
//
// 为什么这样映射（--parts 实测：gate 68 us 里 40 us 是权重元数据、23 us 是 gather）：
//   1) qs[g*4+l] 的 g*4+l 正好等于 lane → 整块 32 字节 qs 一条合并 load 取完，
//      而旧映射（lane = 组内列号）每组都要一条 qs load，一块 8 条。
//   2) scales[g] 的 g = lane>>2 → 4 个不同地址落在同一 sector，一条 load 取完。
//   3) d、dl、dlt 对本 lane 的 8 个元素完全相同 → 提到最外层只算一次。
//   4) 本 lane 需要的一整条 grid 行 = 连续 8 字节 → 一条 8 字节 load
//      （旧映射每组 4 条不同行，8 组 = 32 个 sector）。装进 shared 后
//      更从「4 个 L1 sector」变成一条 LDS。
//   5) x 也变成 8 个连续 float → 两条 float4 load，同一条指令 32 lane 覆盖
//      整块 1 KiB，且被 R 行复用。
//
// 净效果（每块 256 权重）：元数据 3 条 load + grid 1 条 + x 2/R 条，
// 而旧映射是 17 条元数据 + 8 条 gather + 8 条 x。
// ---------------------------------------------------------------------------
namespace cand2 {

template <int32_t WPR, int32_t R, bool USE_SMEM>
__global__ __launch_bounds__(32 * WPR) void tile2_kernel(
    const BlockIQ1S* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols,
    const int8_t (*__restrict__ grid)[8]) {
    extern __shared__ int8_t smem_grid[];

    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t tid = threadIdx.x;

    if constexpr (USE_SMEM) {
        // 16 KiB 表拷进 shared（每线程 16 B × 8 轮 = 128 B）
        const uint4* src = reinterpret_cast<const uint4*>(grid);
        uint4* dst = reinterpret_cast<uint4*>(smem_grid);
        constexpr int32_t kN4 = 2048 * 8 / 16;   // 1024
        for (int32_t i = tid; i < kN4; i += 32 * WPR) dst[i] = __ldg(src + i);
        __syncthreads();
    }
    const int8_t* gt =
        USE_SMEM ? smem_grid : reinterpret_cast<const int8_t*>(grid);

    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;
    const int32_t nblk = n_cols / kIQ1SBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    const BlockIQ1S* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] = W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    const int32_t g_of = lane >> 2;   // 组号 0..7（对应 scales 下标）
    const int32_t l_of = lane & 3;    // 子组号 0..3（对应 qs 下标、qh 的 3 bit 位段）

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * kIQ1SBlockElems +
                          lane * 8;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xb));
        const float4 xc = __ldg(reinterpret_cast<const float4*>(xb + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w,
                             xc.x, xc.y, xc.z, xc.w};

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockIQ1S& b = rowp[r][bi];
                const float d = dh2f(b.d);
                const int32_t gidx =
                    static_cast<int32_t>(b.qs[g_of * 4 + l_of]) |
                    (static_cast<int32_t>((b.scales[g_of] >> (3 * l_of)) & 7u)
                     << 8);
                const uint16_t q = b.scales[g_of];
                const float dl =
                    d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
                const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;
                // w = dl*(grid + dlt) = fma(dl, grid, dl*dlt)
                const float dld = dl * dlt;
                // ★ shared 地址不能走 __ldg（__ldg 只接受 global 空间指针，
                //   传 shared 地址会导致未定义的读，实测直接把 kernel 拖死）
                int64_t gw;
                if constexpr (USE_SMEM) {
                    gw = *reinterpret_cast<const int64_t*>(
                        gt + static_cast<int64_t>(gidx) * 8);
                } else {
                    gw = __ldg(reinterpret_cast<const int64_t*>(gt) + gidx);
                }
                const uint32_t lo = static_cast<uint32_t>(gw);
                const uint32_t hi = static_cast<uint32_t>(gw >> 32);
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const float g0 =
                        static_cast<float>(static_cast<int8_t>(lo >> (8 * j)));
                    const float g1 =
                        static_cast<float>(static_cast<int8_t>(hi >> (8 * j)));
                    acc[r][j & 3] = fmaf(fmaf(dl, g0, dld), xv[j], acc[r][j & 3]);
                    acc[r][j & 3] =
                        fmaf(fmaf(dl, g1, dld), xv[4 + j], acc[r][j & 3]);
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

using RunFn = cudaError_t (*)(const BlockIQ1S*, const float*, float*, int, int,
                              const int8_t (*)[8], cudaStream_t);

template <int32_t WPR, int32_t R, bool SM, int32_t MODE = 15, bool CLUSTER = false>
cudaError_t run(const BlockIQ1S* W, const float* x, float* y, int n_rows,
                int n_cols, const int8_t (*grid)[8], cudaStream_t s) {
    const int blocks = (n_rows + R - 1) / R;
    const size_t sm = SM ? 2048 * 8 : 0;
    tile2_kernel<WPR, R, SM><<<blocks, 32 * WPR, sm, s>>>(W, x, y, n_rows,
                                                          n_cols, grid);
    return cudaGetLastError();
}

struct V2 {
    const char* name;
    RunFn fn;
};

#define V2G(w, r) V2{"w" #w "r" #r " glob", &cand2::run<w, r, false>}
#define V2S(w, r) V2{"w" #w "r" #r " smem", &cand2::run<w, r, true>}
const V2 kVariants2[] = {
    V2G(2, 1), V2G(4, 1), V2G(8, 1),
    V2G(2, 2), V2G(4, 2), V2G(8, 2),
    V2G(2, 4), V2G(4, 4), V2G(8, 4),
    V2G(4, 8),
    V2S(2, 1), V2S(4, 1), V2S(8, 1),
    V2S(2, 2), V2S(4, 2), V2S(8, 2),
    V2S(2, 4), V2S(4, 4), V2S(8, 4),
    V2S(4, 8), V2S(8, 8),
};
#undef V2G
#undef V2S

}  // namespace cand2

// ---------------------------------------------------------------------------
// 候选 3：持久化 block（grid-stride over 行组）+ 可选 shared grid
//
// 为什么要持久化：
//   1) 16 KiB 表每 block 拷一次太贵。gate 的 R=4 有 576 个 block → 576×512
//      sector = 295K sector，摊到 34 SM 是 8.7K cycle（约 5 us），
//      而 LDS gather 省的正是这个量级 —— 拷贝一摊薄就白干。
//      持久化后 block 数固定成 34×N（~136），表只拷 136 次（约 1.2 us）。
//   2) 顺带把「一次 launch 23~25 us」的相对开销压下去（行组全在 kernel 内循环）。
//
// nblocks 由外部给（bps = 每个 SM 起几个 block），可以扫。
// ---------------------------------------------------------------------------
namespace cand3 {

template <int32_t WPR, int32_t R, bool USE_SMEM, int32_t MODE = 15, bool CLUSTER = false>
__global__ __launch_bounds__(32 * WPR) void tile3_kernel(
    const BlockIQ1S* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols,
    const int8_t (*__restrict__ grid)[8], int32_t n_rowgroups) {
    extern __shared__ int8_t smem_grid[];

    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t tid = threadIdx.x;

    if constexpr (USE_SMEM) {
        const uint4* src = reinterpret_cast<const uint4*>(grid);
        uint4* dst = reinterpret_cast<uint4*>(smem_grid);
        constexpr int32_t kN4 = 2048 * 8 / 16;
        for (int32_t i = tid; i < kN4; i += 32 * WPR) dst[i] = __ldg(src + i);
        __syncthreads();
    }
    const int8_t* gt =
        USE_SMEM ? smem_grid : reinterpret_cast<const int8_t*>(grid);

    const int32_t nblk = n_cols / kIQ1SBlockElems;
    const int32_t g_of = lane >> 2;
    const int32_t l_of = lane & 3;
    __shared__ float sred[WPR * R];

    for (int32_t rg = blockIdx.x; rg < n_rowgroups; rg += gridDim.x) {
        const int32_t row0 = rg * R;
        if (row0 >= n_rows) continue;
        const int32_t nrow_here = min(R, n_rows - row0);

        const BlockIQ1S* rowp[R];
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            rowp[r] =
                W + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;
        }

        float acc[R][4];
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
#pragma unroll
            for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
        }

        for (int32_t bi = warp; bi < nblk; bi += WPR) {
            const float* xb = x + static_cast<int64_t>(bi) * kIQ1SBlockElems +
                              lane * 8;
            float xv[8];
            if constexpr ((MODE & 4) != 0) {
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xb));
                const float4 xc = __ldg(reinterpret_cast<const float4*>(xb + 4));
                xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w;
                xv[4] = xc.x; xv[5] = xc.y; xv[6] = xc.z; xv[7] = xc.w;
            } else {
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) xv[j] = 0.25f + j;
            }

#pragma unroll
            for (int32_t r = 0; r < R; ++r) {
                if (r < nrow_here) {
                    const BlockIQ1S& b = rowp[r][bi];
                    float d = 0.0078f;
                    uint16_t q = static_cast<uint16_t>(g_of * 1234 + l_of * 37 +
                                                       bi * 11 + r * 3);
                    int32_t gidx = static_cast<int32_t>(
                        (static_cast<uint32_t>(lane) * 613u +
                         static_cast<uint32_t>(bi) * 29u +
                         static_cast<uint32_t>(r) * 7u) & 2047u);
                    if constexpr ((MODE & 1) != 0) {
                        d = dh2f(b.d);
                        q = b.scales[g_of];
                        gidx = static_cast<int32_t>(b.qs[g_of * 4 + l_of]) |
                               (static_cast<int32_t>((q >> (3 * l_of)) & 7u) << 8);
                    }
                    if constexpr (CLUSTER) {
                        // 把 32 个 lane 的 grid 行压到连续（8 个 sector），
                        // 与「随机 32 行（约 28 个 sector）」对照
                        gidx = ((lane & 7) * 8) + ((bi * 3 + r) & 7);
                    }
                    const float dl =
                        d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
                    const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;
                    const float dld = dl * dlt;
                    int64_t gw = 0x0101010101010101ll;
                    if constexpr ((MODE & 2) != 0) {
                        if constexpr (USE_SMEM) {
                            gw = *reinterpret_cast<const int64_t*>(
                                gt + static_cast<int64_t>(gidx) * 8);
                        } else {
                            gw = __ldg(reinterpret_cast<const int64_t*>(gt) +
                                       gidx);
                        }
                    }
                    const uint32_t lo = static_cast<uint32_t>(gw);
                    const uint32_t hi = static_cast<uint32_t>(gw >> 32);
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const float g0 = static_cast<float>(
                            static_cast<int8_t>(lo >> (8 * j)));
                        const float g1 = static_cast<float>(
                            static_cast<int8_t>(hi >> (8 * j)));
                        acc[r][j & 3] =
                            fmaf(fmaf(dl, g0, dld), xv[j], acc[r][j & 3]);
                        acc[r][j & 3] =
                            fmaf(fmaf(dl, g1, dld), xv[4 + j], acc[r][j & 3]);
                    }
                }
            }
        }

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
        if (tid < R && row0 + tid < n_rows) {
            float s = 0.0f;
#pragma unroll
            for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + tid];
            y[row0 + tid] = s;
        }
        __syncthreads();   // 下一轮会覆盖 sred
    }
}

using RunFn3 = cudaError_t (*)(const BlockIQ1S*, const float*, float*, int, int,
                               const int8_t (*)[8], int, cudaStream_t);

template <int32_t WPR, int32_t R, bool SM, int32_t MODE = 15, bool CLUSTER = false>
cudaError_t run(const BlockIQ1S* W, const float* x, float* y, int n_rows,
                int n_cols, const int8_t (*grid)[8], int nblocks,
                cudaStream_t s) {
    const int rowgroups = (n_rows + R - 1) / R;
    int blocks = nblocks;
    if (blocks <= 0 || blocks > rowgroups) blocks = rowgroups;
    const size_t sm = SM ? 2048 * 8 : 0;
    tile3_kernel<WPR, R, SM, MODE, CLUSTER><<<blocks, 32 * WPR, sm, s>>>(
        W, x, y, n_rows, n_cols, grid, rowgroups);
    return cudaGetLastError();
}

struct V3 {
    const char* name;
    int bps;   // 每个 SM 起几个 block（0 = 按行组数铺满）
    RunFn3 fn;
};

#define V3G(w, r, b) V3{"w" #w "r" #r " glob b" #b, b, &cand3::run<w, r, false>}
#define V3S(w, r, b) V3{"w" #w "r" #r " smem b" #b, b, &cand3::run<w, r, true>}
const V3 kVariants3[] = {
    V3G(4, 4, 0), V3G(8, 4, 0), V3G(4, 8, 0), V3G(8, 8, 0),
    V3S(4, 4, 0), V3S(8, 4, 0), V3S(4, 8, 0), V3S(8, 8, 0),
    V3S(4, 4, 2), V3S(8, 4, 2), V3S(4, 8, 2), V3S(8, 8, 2),
    V3S(4, 4, 3), V3S(8, 4, 3), V3S(4, 8, 3), V3S(8, 8, 3),
    V3S(4, 4, 4), V3S(8, 4, 4), V3S(4, 8, 4), V3S(8, 8, 4),
    V3S(8, 4, 6), V3S(8, 8, 6),
};
#undef V3G
#undef V3S

// 归因用的形状（MODE 位：1=元数据 2=gather 4=x；CLUSTER=把 32 个 grid 行压成连续）
struct V3P {
    const char* name;
    RunFn3 fn;
};
const V3P kModes3[] = {
    {"glob full 15       ", &run<8, 4, false, 15, false>},
    {"glob no-gather 13  ", &run<8, 4, false, 13, false>},
    {"glob coalescedG 15c", &run<8, 4, false, 15, true>},
    {"glob no-x 11       ", &run<8, 4, false, 11, false>},
    {"glob meta+x 5      ", &run<8, 4, false, 5, false>},
    {"glob gather-only 2 ", &run<8, 4, false, 2, false>},
    {"smem full 15       ", &run<8, 4, true, 15, false>},
    {"smem no-gather 13  ", &run<8, 4, true, 13, false>},
    {"smem coalescedG 15c", &run<8, 4, true, 15, true>},
    {"smem gather-only 2 ", &run<8, 4, true, 2, false>},
};

}  // namespace cand3

// ---------------------------------------------------------------------------
// 计时
// ---------------------------------------------------------------------------
struct Stat {
    double best_ms = 0;
    double mean_ms = 0;
    bool ok = false;
};

// ramp_ms: 计时前先空转这么久，把 GPU 从 P8（300 MHz）拉到满载（1.65 GHz）。
// 不做这一步同一份 kernel 会摆动 +-24%。
template <typename Fn>
Stat timeit(Fn&& fn, int iters, int rounds, double ramp_ms = 150.0) {
    Stat st;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    {
        cudaEventRecord(e0);
        float el = 0.0f;
        bool bad = false;
        for (int guard = 0; guard < 20000; ++guard) {
            fn();
            if ((guard & 7) == 7) {
                cudaEventRecord(e1);
                if (cudaEventSynchronize(e1) != cudaSuccess) { bad = true; break; }
                cudaEventElapsedTime(&el, e0, e1);
                if (el >= ramp_ms) break;
            }
        }
        if (!bad && el < static_cast<float>(ramp_ms)) bad = true;
        if (bad) {
            // 预热都没跑起来 = kernel 出错或压根没启动，直接报错退出，不要空转
            std::printf("      [warmup aborted: %s]\n",
                        cudaGetErrorString(cudaGetLastError()));
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            return st;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return st;
    }
    double sum = 0;
    for (int r = 0; r < rounds; ++r) {
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double per = ms / iters;
        if (r == 0 || per < st.best_ms) st.best_ms = per;
        sum += per;
    }
    st.mean_ms = sum / rounds;
    st.ok = true;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return st;
}

void report(const char* tag, const Stat& s, double bytes) {
    if (!s.ok) {
        std::printf("  %-22s  FAILED\n", tag);
        return;
    }
    const double mib = bytes / (1024.0 * 1024.0);
    const double gbs = bytes / (s.best_ms * 1e6);
    std::printf("  %-22s  %8.4f ms  %7.2f GB/s  %5.1f%%  (mean %.4f)\n", tag,
                s.best_ms, gbs, 100.0 * gbs / kPeakGBs, s.mean_ms);
}

// ---------------------------------------------------------------------------
// 数值比对
// ---------------------------------------------------------------------------
void diff_stats(const char* tag, const float* a, const float* ref, int n) {
    double max_abs = 0.0;
    double ss = 0.0;
    int nbit = 0;
    double max_rel = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - ref[i]);
        if (d > max_abs) max_abs = d;
        ss += static_cast<double>(ref[i]) * ref[i];
        if (std::memcmp(&a[i], &ref[i], 4) == 0) ++nbit;
    }
    const double rms = std::sqrt(ss / std::max(n, 1));
    // 非近零元素的最大相对误差（把 1e-3*rms 以下当噪声不计）
    const double thr = 1e-3 * rms;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(ref[i]) > thr) {
            const double rel =
                std::fabs(static_cast<double>(a[i]) - ref[i]) / std::fabs(ref[i]);
            if (rel > max_rel) max_rel = rel;
        }
    }
    std::printf("  %-22s  max|d|=%.3e  max|d|/RMS=%.3e  maxrel=%.3e  bitid=%.2f%%\n",
                tag, max_abs, max_abs / rms, max_rel,
                100.0 * static_cast<double>(nbit) / std::max(n, 1));
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
struct Opt {
    int device = -1;
    int iters = 20;
    int rounds = 5;
    bool sweep = false;
    bool parts = false;
    bool sweep2 = false;
    bool sweep3 = false;
    bool parts3 = false;
    bool verify = false;
    const char* only = nullptr;
    int ref_rows = 8;
};

void usage() {
    std::printf(
        "usage: diag_iq1s_bench_cu [--device N] [--iters N] [--rounds N]\n"
        "                          [--sweep] [--parts] [--verify] [--case NAME]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // 不缓冲：出错时也能看到已经跑到哪
    Opt o;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a[0] == '-' && a[1] == '-') {
            const char* k = a + 2;
            if (!std::strcmp(k, "device")) o.device = std::atoi(next());
            else if (!std::strcmp(k, "iters")) o.iters = std::atoi(next());
            else if (!std::strcmp(k, "rounds")) o.rounds = std::atoi(next());
            else if (!std::strcmp(k, "sweep")) o.sweep = true;
            else if (!std::strcmp(k, "parts")) o.parts = true;
            else if (!std::strcmp(k, "sweep2")) o.sweep2 = true;
            else if (!std::strcmp(k, "sweep3")) o.sweep3 = true;
            else if (!std::strcmp(k, "parts3")) o.parts3 = true;
            else if (!std::strcmp(k, "verify")) o.verify = true;
            else if (!std::strcmp(k, "case")) o.only = next();
            else { usage(); return 1; }
        } else {
            usage();
            return 1;
        }
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("no CUDA device\n");
        return 1;
    }
    int dev = o.device;
    if (dev < 0) {   // 自动挑空闲显存最多的卡
        size_t best = 0;
        for (int i = 0; i < ndev; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
            if (p.totalGlobalMem > best) { best = p.totalGlobalMem; dev = i; }
        }
        if (dev < 0) dev = 0;
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::printf("cudaSetDevice(%d) failed\n", dev);
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("device %d: %s  %d SMs  %.1f GiB  peak %.0f GB/s\n", dev,
                prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024 * 1024),
                kPeakGBs);
    std::printf("  smem/SM %.0f KiB  smem/block %.0f KiB  regs/SM %d  L2 %.1f MiB\n",
                prop.sharedMemPerMultiprocessor / 1024.0,
                prop.sharedMemPerBlock / 1024.0, prop.regsPerMultiprocessor,
                prop.l2CacheSize / (1024.0 * 1024.0));

    // grid 表：host 打包表 -> device 缓冲区（内容与 iq1s.cu 里的 kIQ1SGridCuda 同源）
    int8_t(*d_grid)[8] = nullptr;
    if (cudaMalloc(&d_grid, sizeof(int8_t) * 2048 * 8) != cudaSuccess) {
        std::printf("cudaMalloc(grid) failed\n");
        return 1;
    }
    if (cudaMemcpy(d_grid, dsv41::kIQ1SGrid, sizeof(int8_t) * 2048 * 8,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("grid H2D failed\n");
        return 1;
    }

    // 最大用例的缓冲区
    size_t max_w = 0, max_cols = 0, max_rows = 0;
    for (const Case& c : kCases) {
        const size_t nblk = static_cast<size_t>(c.n_cols) / kIQ1SBlockElems;
        max_w = std::max(max_w, static_cast<size_t>(c.n_rows) * nblk * sizeof(BlockIQ1S));
        max_cols = std::max(max_cols, static_cast<size_t>(c.n_cols));
        max_rows = std::max(max_rows, static_cast<size_t>(c.n_rows));
    }
    std::vector<uint8_t> h_w(max_w);
    std::vector<float> h_x(max_cols), h_y(max_rows), h_y2(max_rows), h_y3(max_rows);

    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_y2 = nullptr;
    float* d_ref = nullptr;
    if (cudaMalloc(&d_w, max_w) != cudaSuccess || cudaMalloc(&d_x, max_cols * 4) != cudaSuccess ||
        cudaMalloc(&d_y, max_rows * 4) != cudaSuccess || cudaMalloc(&d_y2, max_rows * 4) != cudaSuccess ||
        cudaMalloc(&d_ref, max_cols * 4) != cudaSuccess) {
        std::printf("cudaMalloc failed\n");
        return 1;
    }

    // 空 kernel 的启动开销（这台机每个 launch 23~25 us，低于它的优化没意义）
    const Stat nop = timeit([] { nop_kernel<<<1, 32>>>(); }, o.iters, o.rounds);
    report("nop launch", nop, 0.0);

    for (const Case& c : kCases) {
        if (o.only && std::strcmp(o.only, c.name) != 0) continue;
        const size_t nblk = static_cast<size_t>(c.n_cols) / kIQ1SBlockElems;
        const size_t nblocks = static_cast<size_t>(c.n_rows) * nblk;
        const size_t wbytes = nblocks * sizeof(BlockIQ1S);

        g_rng = 0x243F6A8885A308D3ull;
        fill_iq1s(h_w.data(), nblocks);
        for (size_t i = 0; i < static_cast<size_t>(c.n_cols); ++i) h_x[i] = rnd_unit();
        if (cudaMemcpy(d_w, h_w.data(), wbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_x, h_x.data(), c.n_cols * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::printf("%s: H2D failed\n", c.name);
            return 1;
        }

        std::printf("\n== %s  %d x %d   nblk=%zu   %.2f MiB ==\n", c.name, c.n_rows,
                    c.n_cols, nblk, static_cast<double>(wbytes) / (1024.0 * 1024.0));

        // 引擎 dispatch（当前 iq1s.cu 的真实路径）
        GemvIq1sDesc desc{};
        desc.weights = reinterpret_cast<const BlockIQ1S*>(d_w);
        desc.x = d_x;
        desc.y = d_y;
        desc.n_rows = c.n_rows;
        desc.n_cols = c.n_cols;
        const Stat eng = timeit([&] { gemv_iq1s(desc, 0); }, o.iters, o.rounds);
        report("engine dispatch", eng, static_cast<double>(wbytes));

        // 旧 warp kernel（基线）
        const Stat old = timeit(
            [&] { oldk::run(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid, 0); },
            o.iters, o.rounds);
        report("old warp kernel", old, static_cast<double>(wbytes));

        // 第二次测引擎路径：区分「第一个被测量的 kernel 被低时钟惩罚」与真实代码差异
        {
            const Stat eng2 =
                timeit([&] { gemv_iq1s(desc, 0); }, o.iters, o.rounds);
            report("engine dispatch #2", eng2, static_cast<double>(wbytes));
        }

        // 同字节流式读上限（不做 decode）
        {
            const long long n4 = static_cast<long long>(wbytes / 16);
            const int blocks = 30 * 8;
            const Stat s = timeit(
                [&] { stream_read_kernel<<<blocks, 256>>>(
                          reinterpret_cast<const float4*>(d_w), n4, d_y); },
                o.iters, o.rounds);
            report("stream read (ceiling)", s, static_cast<double>(wbytes));
        }

        // 候选 3：持久化 block（bps = 每 SM 的 block 数，0 = 铺满行组）
        if (o.sweep3) {
            std::printf("  -- sweep3 (persistent + smem grid) --\n");
            for (const cand3::V3& v : cand3::kVariants3) {
                const int blocks =
                    v.bps > 0 ? v.bps * prop.multiProcessorCount : 0;
                const Stat s = timeit(
                    [&] {
                        v.fn(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid,
                             blocks, 0);
                    },
                    o.iters, o.rounds, 60.0);
                report(v.name, s, static_cast<double>(wbytes));
            }
            if (o.verify) {
                const int blocks = 4 * prop.multiProcessorCount;
                cand3::run<8, 4, true>(desc.weights, d_x, d_y, c.n_rows, c.n_cols,
                                       d_grid, blocks, 0);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    cudaMemcpy(h_y3.data(), d_y, c.n_rows * 4,
                               cudaMemcpyDeviceToHost);
                    diff_stats("persist smem w8r4 vs old", h_y3.data(),
                               h_y2.data(), c.n_rows);
                } else {
                    std::printf("  persist verify FAILED\n");
                }
            }
        }

        // 归因（新映射）：MODE 位逐项关掉
        if (o.parts3) {
            std::printf("  -- parts3 (lane=g*4+l, w8r4) --\n");
            for (const cand3::V3P& p : cand3::kModes3) {
                const Stat s = timeit(
                    [&] {
                        p.fn(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid,
                             0, 0);
                    },
                    o.iters, o.rounds, 60.0);
                report(p.name, s, static_cast<double>(wbytes));
            }
        }

        // 成分拆解：W(权重) / G(grid gather) / X(x) 逐项关掉
        if (o.parts) {
            std::printf("  -- parts breakdown (tile w4r2) --\n");
            for (const parts::PVariant& p : parts::kModes) {
                const Stat s = timeit(
                    [&] {
                        p.fn(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid,
                             0);
                    },
                    o.iters, o.rounds, 60.0);
                report(p.name, s, static_cast<double>(wbytes));
            }
        }

        // 候选 2 扫描：新 lane 映射（lane=g*4+l），grid 分别放 global / shared
        if (o.sweep2) {
            std::printf("  -- sweep2 (lane=g*4+l) --\n");
            for (const cand2::V2& v : cand2::kVariants2) {
                const Stat s = timeit(
                    [&] {
                        v.fn(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid,
                             0);
                    },
                    o.iters, o.rounds, 60.0);
                report(v.name, s, static_cast<double>(wbytes));
            }
            // 新映射的数值：与旧 kernel 逐元素比（取 w4r2 两个版本各一次）
            if (o.verify) {
                struct { const char* tag; cand2::RunFn fn; } checks[] = {
                    {"new smem w4r2 vs old", &cand2::run<4, 2, true>},
                    {"new glob w4r2 vs old", &cand2::run<4, 2, false>},
                };
                for (const auto& ck : checks) {
                    ck.fn(desc.weights, d_x, d_y, c.n_rows, c.n_cols, d_grid, 0);
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        std::printf("  %s FAILED\n", ck.tag);
                        continue;
                    }
                    cudaMemcpy(h_y3.data(), d_y, c.n_rows * 4,
                               cudaMemcpyDeviceToHost);
                    diff_stats(ck.tag, h_y3.data(), h_y2.data(), c.n_rows);
                }
            }
        }

        // ---- 数值比对 ----
        if (o.verify) {
            std::printf("  -- numeric --\n");
            (void)cudaGetLastError();
            oldk::run(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid, 0);
            gemv_iq1s(desc, 0);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::printf("  verify run failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            cudaMemcpy(h_y.data(), d_y, c.n_rows * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_y2.data(), d_y2, c.n_rows * 4, cudaMemcpyDeviceToHost);
            diff_stats("engine vs old", h_y.data(), h_y2.data(), c.n_rows);

            // dequant + double 参考（前 ref_rows 行）
            const int nr = std::min(o.ref_rows, c.n_rows);
            std::vector<float> h_deq(c.n_cols);
            std::vector<double> ref(nr, 0.0);
            for (int r = 0; r < nr; ++r) {
                const BlockIQ1S* rowp = desc.weights + static_cast<int64_t>(r) * nblk;
                if (dequant_iq1s_row(rowp, d_ref, c.n_cols, 0) != cudaSuccess) {
                    std::printf("  dequant failed\n");
                    return 1;
                }
                cudaMemcpy(h_deq.data(), d_ref, c.n_cols * 4, cudaMemcpyDeviceToHost);
                double s = 0.0;
                for (int i = 0; i < c.n_cols; ++i)
                    s += static_cast<double>(h_deq[i]) * h_x[i];
                ref[r] = s;
            }
            double e_eng = 0.0, e_old = 0.0, rms_ref = 0.0;
            for (int r = 0; r < nr; ++r) {
                e_eng = std::max(e_eng, std::fabs(static_cast<double>(h_y[r]) - ref[r]));
                e_old = std::max(e_old, std::fabs(static_cast<double>(h_y2[r]) - ref[r]));
                rms_ref += ref[r] * ref[r];
            }
            rms_ref = std::sqrt(rms_ref / nr);
            std::printf("  ref(double) %2d rows: RMS=%.6e  engine max|d|/RMS=%.3e  old max|d|/RMS=%.3e\n",
                        nr, rms_ref, e_eng / rms_ref, e_old / rms_ref);
        }

        // ---- (WPR,R) 网格 ----
        if (o.sweep) {
            std::printf("  -- sweep (WPR warps/row, R rows/block) --\n");
            for (const cand::Variant& v : cand::kVariants) {
                const Stat s = timeit(
                    [&] {
                        v.fn(desc.weights, d_x, d_y2, c.n_rows, c.n_cols, d_grid,
                             0);
                    },
                    o.iters, o.rounds, 60.0);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "w%d r%d", v.wpr, v.r);
                report(tag, s, static_cast<double>(wbytes));
            }
            // 选型后与旧 kernel 对一遍，确认 sweep 里的拷贝没走样
            if (o.verify) {
                for (const cand::Variant& v : cand::kVariants) {
                    if (v.wpr != 4 || v.r != 1) continue;
                    v.fn(desc.weights, d_x, d_y, c.n_rows, c.n_cols, d_grid, 0);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_y3.data(), d_y, c.n_rows * 4, cudaMemcpyDeviceToHost);
                    diff_stats("cand w4r1 vs old", h_y3.data(), h_y2.data(), c.n_rows);
                }
            }
        }
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_y2);
    cudaFree(d_ref);
    cudaFree(d_grid);
    return 0;
}
