// ============================================================================
// iq1s.cu -- IQ1_S 的 GEMV（MoE 专家 gate / up / down 全走这里）
//
// 当前产品路径只有 gemv_iq1s_tile<WPR,R>：一个 block 算 R 行，每行由 WPR 个
// warp 分摊块。历史上那两条 kernel（block-per-row 256 线程、warp-per-row）
// 已被替换，需要对照实现看 git 历史；逐元素比对用的旧实现在
// tools/diag_iq1s_bench.cu 的 oldk 命名空间里有一份拷贝。
// ============================================================================
#include "cuda/iq1s.cuh"

#include <cstdio>
#include <cstring>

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
        v = frac ? __int_as_float(0x7FC00000) : __int_as_float(0x7F800000);
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        v = __uint_as_float(bits);
    }
    return sign ? -v : v;
}

// 真实的 IQ1_S 网格：2048 项，每项 8 个 int8，值域 {-1,0,+1}
//
// 旧的 kTernaryGrid[16][8] 是占位实现，有三处错误：
//   1. 只有 16 种模式（应为 2048）
//   2. lane 4-7 恒为 0（真实网格 8 个 lane 都用）
//   3. 没有 -1（真实网格每 lane 约 1200 次用到 -1）
// IQ1_S 占 72.51 GiB（总权重 63.6%），这个错误影响全部专家的 gate/up。
#include "iq_grids_cuda.cuh"

__device__ __forceinline__ float dequant_one(const BlockIQ1S& b, int i) {
    // 按 ggml 的 dequantize_row_iq1_s。
    //
    // ★ 旧实现最容易搞错的地方（已修，勿回退）：
    //   1. `qs` 不是符号位，它是 **grid 索引的低 8 位**。
    //      完整索引 = qs[ib*4+l] | (((qh[ib] >> 3*l) & 7) << 8)，共 11 bit → 2048 项。
    //   2. grid 值本身已经是 {-1, 0, +1}，**不需要**再乘一个 sign。
    //      （旧实现从 qs 取符号位，等于把索引当成了符号表，结果与官方零相关。）
    //   3. 每 32 权重还有独立 scale：dl = d * (2*((qh[ib]>>12)&7) + 1)，1..15 倍。
    //      旧实现完全丢了这一项。
    //   4. delta 是 ±0.125（符号位在 qh 的 bit15），不是整数。
    const int ib = i >> 5;
    const int l = (i & 31) >> 3;
    const uint16_t qh = b.scales[ib];
    const float d = h2f(b.d);
    const int idx = static_cast<int>(b.qs[ib * 4 + l]) |
                    (static_cast<int>((qh >> (3 * l)) & 7u) << 8);
    const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? -IQ1S_DELTA_CUDA : IQ1S_DELTA_CUDA;
    const int j = i & 7;
    return dl * (static_cast<float>(__ldg(&kIQ1SGridCuda[idx][j])) + delta);
}

// ---------------------------------------------------------------------------
// IQ1_S GEMV：一个 block 处理 R 行，每行由 WPR 个 warp 分摊块。
//
// lane → 元素映射（本次改写的核心）：lane = g*4 + l，一个 lane 拥有
// 「第 g 组、第 l 个子组」的 8 个连续元素（j = 0..7）；块内 256 元素 = 32 lane × 8。
//
// 为什么这个映射能把访存事务压到最少（归因见 tools/diag_iq1s_bench.cu --parts3）：
//   1) qs[g*4+l] 的下标正好等于 lane → 整块 32 字节 qs 一条合并 load；
//      旧映射（lane = 组内列号）每组要一条，一块 8 条。
//   2) scales[g]，g = lane>>2 → 4 个不同地址落在同一个 sector，一条 load。
//   3) 本 lane 要的 grid 行是**连续 8 字节** → 一条 8 字节 __ldg；
//      旧映射每组要 4 条不同行，一块 32 个 sector、每个 sector 只用 8 字节。
//   4) x 是 8 个连续 float → 两条 float4 load，32 lane 一条指令覆盖整块 1 KiB，
//      且 xv 提到 r 循环外，被 R 行复用。
//   5) d / dl / dlt / dl*dlt 对本 lane 的 8 个元素完全相同 → 每个 (行,块) 只算一次，
//      并把 w = dl*(grid + dlt) 写成 fma(dl, grid, dl*dlt)，每元素省一次乘。
//
// 实测（CMP 40HX，2.20 MiB 权重，min-of-5，计时前空转 150 ms 升频，
// 新旧 kernel 在同一进程里交替测）：
//   gate 2304x5120 (nblk=20)：旧 0.0725 ms/31.8 GB/s → 新 w4r4 0.0415 ms/55.6 GB/s
//   down 5120x2304 (nblk= 9)：旧 0.0719 ms/32.0 GB/s → 新 w2r4 0.0429 ms/53.7 GB/s
// 同字节流式读的上限是 146~187 GB/s。剩下的差距不是显存、也不是并行度：
// 把 grid gather 整个去掉仍有 26.9 us —— PTX 里每元素两条 cvt
// （cvt.s16.s8 + cvt.rn.f32.s16），Turing 的 CVT 吞吐是 16/SM/cycle = 0.5
// warp-inst/cycle，每 block-row 16 条 ÷ 0.5 = 33 cycle，1355 block-row/SM ≈ 26 us，
// 与实测地板吻合。也就是说这个 kernel 现在是 ALU（int8→float）受限。
//
// 注意 kIQ1SGridCuda 必须保持 __device__ 全局 + __ldg，**不要**改成 __constant__：
// 2048 项 × 8 B = 16 KB，超出 constant cache 的有效广播范围，实测慢 1.32 倍。
// ---------------------------------------------------------------------------
template <int32_t WPR, int32_t R, bool X4>
__global__ __launch_bounds__(32 * WPR) void gemv_iq1s_tile(
    const BlockIQ1S* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int32_t n_rows, int32_t n_cols,
    const int8_t* __restrict__ grid) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    if (row0 >= n_rows) return;

    const int32_t nblk = n_cols / kIQ1SBlockElems;
    const int32_t nrow_here = min(R, n_rows - row0);

    // 行数不足时把多出来的指针钳到第 0 行，保证地址合法，结果丢弃
    const BlockIQ1S* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        rowp[r] =
            W + static_cast<long long>(row0 + (r < nrow_here ? r : 0)) * nblk;
    }

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;
    }

    const int32_t g_of = lane >> 2;   // 组号 0..7（scales 下标）
    const int32_t l_of = lane & 3;    // 子组号 0..3（qs 下标 / qh 的 3 bit 位段）

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb =
            x + static_cast<long long>(bi) * kIQ1SBlockElems + lane * 8;
        float xv[8];
        if (X4) {
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xb));
            const float4 xc = __ldg(reinterpret_cast<const float4*>(xb + 4));
            xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w;
            xv[4] = xc.x; xv[5] = xc.y; xv[6] = xc.z; xv[7] = xc.w;
        } else {
            // x 不是 16 字节对齐时的退路（实际调用点都是 cudaMalloc 基址）
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) xv[j] = __ldg(xb + j);
        }

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockIQ1S& b = rowp[r][bi];
                const float d = h2f(b.d);
                const uint16_t q = b.scales[g_of];
                const int32_t gidx =
                    static_cast<int32_t>(b.qs[g_of * 4 + l_of]) |
                    (static_cast<int32_t>((q >> (3 * l_of)) & 7u) << 8);
                const float dl =
                    d * static_cast<float>(2 * ((q >> 12) & 7u) + 1);
                const float dlt = (q & 0x8000u) ? -0.125f : 0.125f;
                // w = dl*(grid + dlt) = fma(dl, grid, dl*dlt)，每元素省一次乘
                const float dld = dl * dlt;
                const long long gw = __ldg(reinterpret_cast<const long long*>(
                    grid + static_cast<long long>(gidx) * 8));
                const uint32_t lo = static_cast<uint32_t>(gw);
                const uint32_t hi = static_cast<uint32_t>(gw >> 32);
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const float g0 =
                        static_cast<float>(static_cast<int8_t>(lo >> (8 * j)));
                    const float g1 =
                        static_cast<float>(static_cast<int8_t>(hi >> (8 * j)));
                    acc[r][j & 3] =
                        fmaf(fmaf(dl, g0, dld), xv[j], acc[r][j & 3]);
                    acc[r][j & 3] =
                        fmaf(fmaf(dl, g1, dld), xv[4 + j], acc[r][j & 3]);
                }
            }
        }
    }

    // 两级归约：每个 warp 先把 R 路折成 1 个，再由前 R 个线程跨 warp 汇总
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

__global__ void dequant_row_kernel(const BlockIQ1S* __restrict__ src,
                                   float* __restrict__ dst, int n_cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cols) return;
    const int bi = idx / kIQ1SBlockElems;
    const int off = idx % kIQ1SBlockElems;
    dst[idx] = dequant_one(src[bi], off);
}

}  // namespace

cudaError_t gemv_iq1s(const GemvIq1sDesc& d, cudaStream_t stream) {
    if (!d.weights || !d.x || !d.y) return cudaErrorInvalidValue;
    if (d.n_rows <= 0 || d.n_cols <= 0) return cudaErrorInvalidValue;
    if (d.n_cols % kIQ1SBlockElems != 0) return cudaErrorInvalidValue;

    const int32_t nblk = d.n_cols / kIQ1SBlockElems;
    // 把 grid 表当参数传进去（不走符号地址）—— 实测比直接 __ldg 符号快约 30%
    //
    // ★★ 必须用 cudaGetSymbolAddress 取**设备**地址 ★★
    //
    // kIQ1SGridCuda 是 __device__ 符号。原来这里写的是
    //     const int8_t* kGrid = &kIQ1SGridCuda[0][0];
    // 那是在 **host 代码**里对 __device__ 符号取地址，拿到的是 nvcc 生成的
    // 主机侧影子数组地址，不是设备地址。把它传给 kernel 后
    // __ldg(grid + gidx*8) 就会踩主机内存，报 cudaErrorIllegalAddress(700)。
    //
    // 后果：自 183a074「网格移到全局内存(__ldg)」起，IQ1_S 的 GEMV 每次启动都
    // 返回 ok 但同步时报 700 —— ExpertStream 于是**静默回退 CPU**，
    // 每 token 240 个路由专家全部在 CPU 上算。实测这正是 moe_experts
    // 670~980 ms 的来源（2.79 ms/专家 = 页热多线程 CPU 前向量级），
    // 而 GPU 上这条 kernel 只需 0.0725 ms/次（720 次 = 52 ms/token）。
    //
    // tools/diag_iq1s_gridcheck.cu 可直接打印两个地址的对比：
    //   host expr        = 00007FF70A607120  (type=0, 主机)
    //   cudaGetSymbolAddress = 0000001D04C00000  (type=2, 设备)
    // ★ 必须**按设备**缓存 ★
    //
    // __device__ 变量在每张卡上各有一份，cudaGetSymbolAddress 返回的是
    // **当前设备**那份的地址。而 use_mt 双卡路径下两个线程在不同设备上
    // 并发调本函数 —— 如果只用一个全局 static，先初始化的那个设备地址
    // 会被另一张卡的 kernel 用到，直接 illegal memory access。
    // 实测现象正是「同一二进制，有时全对、有时 8 次回退」的随机失败。
    struct GridCache {
        const int8_t* ptr[16] = {nullptr};
    };
    static GridCache g_cache;
    int32_t cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return cudaErrorInvalidDevice;
    if (cur_dev < 0 || cur_dev >= 16) return cudaErrorInvalidDevice;
    if (g_cache.ptr[cur_dev] == nullptr) {
        void* sym = nullptr;
        if (cudaGetSymbolAddress(&sym, kIQ1SGridCuda) != cudaSuccess ||
            sym == nullptr) {
            return cudaErrorInvalidDevicePointer;
        }
        g_cache.ptr[cur_dev] = static_cast<const int8_t*>(sym);
    }
    const int8_t* kGrid = g_cache.ptr[cur_dev];
    const bool x4 = (reinterpret_cast<uintptr_t>(d.x) & 15u) == 0;

    // (WPR,R) 选型来自 tools/diag_iq1s_bench.cu --sweep2 的实测网格（GB/s，同一块卡）：
    //   gate nblk=20, 2304 行：w4r4 55.6  w2r4 53.6  w4r2 51.0  w8r4 50.7  w4r1 41.0
    //   down nblk= 9, 5120 行：w2r4 53.7  w4r4 52.6  w2r2 50.4  w4r2 48.3  w4r1 38.9
    // 结论：R=4 在两种形状上都最好（x 被 R 行复用摊薄，block 数仍充足 576 / 1280）；
    // nblk 大的形状用 4 warp/行，nblk 小于 16 的用 2 warp/行 —— nblk=9 时
    // 4 个 warp 只能分到 3/2/2/2 个块，摊不平。
    // R=4 的 block 数与旧 kernel 完全一致（旧 kernel 是 4 warp/block 各算一行），
    // 所以没有「block 数变少喂不饱 SM」的新风险。
    constexpr int32_t R = 4;
    const int blocks = (d.n_rows + R - 1) / R;
    if (nblk >= 16) {
        if (x4) {
            gemv_iq1s_tile<4, R, true><<<blocks, 128, 0, stream>>>(
                d.weights, d.x, d.y, d.n_rows, d.n_cols, kGrid);
        } else {
            gemv_iq1s_tile<4, R, false><<<blocks, 128, 0, stream>>>(
                d.weights, d.x, d.y, d.n_rows, d.n_cols, kGrid);
        }
    } else {
        if (x4) {
            gemv_iq1s_tile<2, R, true><<<blocks, 64, 0, stream>>>(
                d.weights, d.x, d.y, d.n_rows, d.n_cols, kGrid);
        } else {
            gemv_iq1s_tile<2, R, false><<<blocks, 64, 0, stream>>>(
                d.weights, d.x, d.y, d.n_rows, d.n_cols, kGrid);
        }
    }
    return cudaGetLastError();
}

cudaError_t dequant_iq1s_row(const BlockIQ1S* src, float* dst,
                             int32_t n_cols, cudaStream_t stream) {
    if (!src || !dst || n_cols <= 0) return cudaErrorInvalidValue;
    if (n_cols % kIQ1SBlockElems != 0) return cudaErrorInvalidValue;
    const int threads = 256;
    const int blocks = (n_cols + threads - 1) / threads;
    dequant_row_kernel<<<blocks, threads, 0, stream>>>(src, dst, n_cols);
    return cudaGetLastError();
}

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

bool describe_device(int index, char* buf, int buf_len) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, index) != cudaSuccess) return false;
    std::snprintf(buf, static_cast<size_t>(buf_len),
                  "%s  SM %d.%d  %.1f GiB  %d SMs",
                  p.name, p.major, p.minor,
                  static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024 * 1024),
                  p.multiProcessorCount);
    return true;
}

}  // namespace cuda
}  // namespace dsv41
