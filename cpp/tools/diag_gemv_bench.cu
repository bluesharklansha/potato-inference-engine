// ============================================================================
// diag_gemv_bench.cu —— Q6_K / Q5_K / Q8_0 / IQ1_S 的 GEMV 独立基准
//
// 为什么需要这个文件：
//   tools/diag_gemv_bench.cpp 必须加载真实 GGUF 才能测，而且形状由模型固定，
//   没法做「同一形状换 kernel 变体」的 A/B。这个工具用固定种子的合成权重
//   （只保证 scale 落在真实量级，不参与语义），把 V4.1 里真实的形状钉死，
//   直接调引擎的 dispatch 入口（gemv_q6k / gemv_q5k / gemv_q8_0 / gemv_iq1s），
//   所以测出来的就是引擎实际走的那条路径。
//
// 用法：
//   diag_gemv_bench_cu                     # 自动挑空闲显存最多的卡
//   diag_gemv_bench_cu --device 1          # 指定卡
//   diag_gemv_bench_cu --iters 20 --rounds 7
//   diag_gemv_bench_cu --dump <dir>        # 导出每个用例的 y（旧/新逐元素比对）
//   diag_gemv_bench_cu --verify            # 与 host double 参考比对，验证 decode
//   diag_gemv_bench_cu --sweep             # 额外扫候选 kernel 的 (WPR,R) 网格
//
// 报告口径：
//   MiB  = 权重矩阵字节数（一次 GEMV 必须读的全部权重；x 只有 n_in*4 字节，
//          而且全程命中 L1/L2，单独列在表头，不计入）
//   GB/s = MiB / ms
//   %    = GB/s / 448（CMP 40HX 单卡理论显存带宽）
//
// 注意：本文件的字符串字面量必须是纯 ASCII。nvcc 13.3 无论加不加 BOM 都会在
// 含中文的字符串字面量上报 "missing closing quote"；中文注释没问题。
//
// ---- 关于 --sweep 里的候选 kernel -------------------------------------------
//   namespace cand 下是参数化候选：WPR = 每行用几个 warp 分块，R = 每 warp 处理几行。
//   lane→元素的映射与 gemv_qk.cu / gemv_q8.cu 里最终采用的版本一致（lane 负责
//   256 元素块里的 8 个元素）。它存在只是为了让 (WPR,R) 的选型有数据支撑；
//   如果改了 gemv_qk.cu / gemv_q8.cu 里的实现，记得同步这里，否则网格数据会失真。
// ============================================================================
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda/gemv_q8.cuh"
#include "cuda/gemv_qk.cuh"
#include "cuda/iq1s.cuh"

using namespace dsv41::cuda;

namespace {

constexpr double kPeakGBs = 448.0;   // CMP 40HX（GA106，8 GiB）官方带宽

// ---------------------------------------------------------------------------
// 基础工具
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

// fp16 -> fp32，与 kernel 里的 h2f 同实现（避免依赖 <cuda_fp16.h>）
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

// fp32 -> fp16（只用于生成常数级 scale，丢掉次正规与溢出特例）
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

// ---------------------------------------------------------------------------
// 合成权重：字节随机，但 scale 落在真实量级，保证 y 不溢出也不退化成 0
// ---------------------------------------------------------------------------
void fill_q6k(uint8_t* p, size_t nblocks) {
    auto* b = reinterpret_cast<BlockQ6K*>(p);
    for (size_t i = 0; i < nblocks; ++i) {
        for (int k = 0; k < 128; ++k) b[i].ql[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 64; ++k) b[i].qh[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 16; ++k) {
            // 真实 Q6_K 的 int8 子块 scale 量级 ±40
            b[i].scales[k] = static_cast<int8_t>(rnd_unit() * 40.0f);
        }
        b[i].d = f2h_host(0.0021f);
    }
}

void fill_q5k(uint8_t* p, size_t nblocks) {
    auto* b = reinterpret_cast<BlockQ5K*>(p);
    for (size_t i = 0; i < nblocks; ++i) {
        for (int k = 0; k < 12; ++k) b[i].scales[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 32; ++k) b[i].qh[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 128; ++k) b[i].qs[k] = static_cast<uint8_t>(rnd32());
        b[i].d = f2h_host(0.0026f);
        b[i].dmin = f2h_host(0.0026f);
    }
}

void fill_q8_0(uint8_t* p, size_t nblocks) {
    auto* b = reinterpret_cast<BlockQ8_0G*>(p);
    for (size_t i = 0; i < nblocks; ++i) {
        for (int k = 0; k < 32; ++k) {
            b[i].qs[k] = static_cast<int8_t>(
                static_cast<int32_t>(rnd32() % 255) - 127);
        }
        b[i].d = f2h_host(0.0019f);
    }
}

void fill_iq1s(uint8_t* p, size_t nblocks) {
    auto* b = reinterpret_cast<BlockIQ1S*>(p);
    for (size_t i = 0; i < nblocks; ++i) {
        for (int k = 0; k < 32; ++k) b[i].qs[k] = static_cast<uint8_t>(rnd32());
        for (int k = 0; k < 8; ++k)
            b[i].scales[k] = static_cast<uint16_t>(rnd32());
        b[i].d = f2h_host(0.0078f);
    }
}

// ---------------------------------------------------------------------------
// 用例表：形状来自 V4.1 的真实张量
// ---------------------------------------------------------------------------
enum WType { kQ6K = 14, kQ5K = 13, kQ8_0 = 8, kIQ1S = 19 };

struct Case {
    const char* name;
    int n_out;
    int n_in;
    WType type;
};

const Case kCases[] = {
    {"wo_b", 5120, 8192, kQ6K},      // attention 输出投影（层 0-26）
    {"wo_b", 5120, 8192, kQ5K},      // attention 输出投影（层 27-39）
    {"wq_b", 32768, 1280, kQ6K},     // Q 上投影，最大 n_out，nblk=5
    {"wq_a", 1280, 5120, kQ6K},      // Q 降维
    {"wkv", 512, 5120, kQ6K},        // KV 投影
    {"wo_b8", 5120, 8192, kQ8_0},    // Q8_0 对照：同 wo_b 形状
    {"wq_b8", 32768, 1280, kQ8_0},   // Q8_0 对照：同 wq_b 形状
    {"xpert", 2304, 5120, kIQ1S},    // 专家 gate（已优化过的 IQ1_S，只作对照）
};

const char* tname(WType t) {
    switch (t) {
        case kQ6K: return "Q6_K";
        case kQ5K: return "Q5_K";
        case kQ8_0: return "Q8_0";
        case kIQ1S: return "IQ1_S";
    }
    return "?";
}

size_t block_bytes(WType t) {
    switch (t) {
        case kQ6K: return sizeof(BlockQ6K);
        case kQ5K: return sizeof(BlockQ5K);
        case kQ8_0: return sizeof(BlockQ8_0G);
        case kIQ1S: return sizeof(BlockIQ1S);
    }
    return 0;
}

int block_elems(WType t) { return (t == kQ8_0) ? 32 : 256; }

size_t weight_bytes(const Case& c) {
    const size_t nblk = static_cast<size_t>(c.n_in) / block_elems(c.type);
    return static_cast<size_t>(c.n_out) * nblk * block_bytes(c.type);
}

// dispatch：与引擎调用完全一致的入口
cudaError_t run_case(const Case& c, const void* W, const float* x, float* y,
                     cudaStream_t s) {
    switch (c.type) {
        case kQ6K:
            return gemv_q6k(static_cast<const BlockQ6K*>(W), x, y, c.n_out,
                            c.n_in, s);
        case kQ5K:
            return gemv_q5k(static_cast<const BlockQ5K*>(W), x, y, c.n_out,
                            c.n_in, s);
        case kQ8_0:
            return gemv_q8_0(static_cast<const BlockQ8_0G*>(W), x, y, c.n_out,
                             c.n_in, s);
        case kIQ1S: {
            GemvIq1sDesc d;
            d.weights = static_cast<const BlockIQ1S*>(W);
            d.x = x;
            d.y = y;
            d.n_rows = c.n_out;
            d.n_cols = c.n_in;
            return gemv_iq1s(d, s);
        }
    }
    return cudaErrorInvalidValue;
}

// ---------------------------------------------------------------------------
// 计时
// ---------------------------------------------------------------------------
struct Stat {
    double best_ms = 0;
    double mean_ms = 0;
    bool ok = false;
};

// ramp_ms: 计时前先跑这么久的「热身」，目的是把 GPU 从 P8 的低时钟拉上来。
// 实测空闲时 clocks.sm=300 MHz、满载 1.65 GHz；GEMV 是延迟受限的，
// 不拉时钟会让同一份 kernel 的数字摆动 ±24%（0.167 ↔ 0.207 ms）。
template <typename Fn>
Stat timeit(Fn&& fn, int iters, int rounds, double ramp_ms = 150.0) {
    Stat st;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // 预热：内核加载 + 缓存冷启动 + 时钟爬升
    {
        cudaEventRecord(e0);
        float el = 0.0f;
        for (int guard = 0; guard < 200000; ++guard) {
            fn();
            if ((guard & 7) == 7) {
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&el, e0, e1);
                if (el >= ramp_ms) break;
            }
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

// ---------------------------------------------------------------------------
// 内存天花板探针
//
// 目的：把「kernel 慢」拆成两种可能——被 decode 的 ALU/指令量卡住，还是被显存卡住。
//   peak_stream : 对齐 float4 流式读 32 MiB，得到这块卡的真实可达带宽
//   peak_flat   : 把同一个权重缓冲区当 float4 顺序读一遍（不做任何 decode），
//                 得到「同样字节、同样的卡」的上限
//   nop         : 空 kernel，量启动开销
// 如果 peak_flat 也只有 190 GB/s，那不是 kernel 的问题，是卡/带宽；
// 如果 peak_flat 到 330 GB/s 而 kernel 只有 190，说明还有 decode 侧的余量。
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
    if (s == 1.2345678e30f) sink[0] = s;   // 防止整段被优化掉
}

// ---------------------------------------------------------------------------
// 候选 kernel（--sweep 用）：参数化 WPR（每行几个 warp）× R（每 warp 几行）
//
// lane→元素映射：32 个 lane 覆盖 256 元素块里的 32 个「列位置」l，
// 每个 lane 负责 l、l+32、l+64、l+96（半块 0）与 128+l…（半块 1），共 8 个元素。
// 这样 ql[l]、ql[l+32]、qh[l] 在 warp 内都是连续 32 字节，天然合并。
// ---------------------------------------------------------------------------
namespace cand {

__device__ __forceinline__ float ch2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (e == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (e == 31) {
        v = (frac != 0) ? __int_as_float(0x7fffffff) : __int_as_float(0x7f800000);
    } else {
        v = __uint_as_float(((e - 15 + 127) << 23) | (frac << 13));
    }
    return sign ? -v : v;
}

__device__ __forceinline__ void csm(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = ((q[j + 4] >> 4) & 0x0F) | ((q[j] >> 6) << 4);
    }
}

// ---- Q6_K ----
// MODE 只用于 --probe 归因，正式路径用 0：
//   0 完整   1 x 换成常数（去掉 x 的 load 与 L1 压力）
//   2 scale 换成由 lane 推出的常数（去掉 8 次 broadcast load）
//   3 只保留权重 load 与最简累加（去掉 x、scale、decode）
template <int WPR, int R, int MODE = 0>
__global__ __launch_bounds__(32 * WPR) void q6k(const BlockQ6K* __restrict__ w,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    const int32_t nblk = n_cols / 256;
    const int32_t nrow_here = min(R, n_rows - row0);
    if (nrow_here <= 0) return;

    const BlockQ6K* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;

    const int32_t is = lane >> 4;

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * 256;
        // 一个 lane 的 8 个 x 值，与 R 无关 → 只取一次，被 R 行复用
        float xv[8];
        if (MODE == 1 || MODE == 3) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) xv[k] = 1.0f;
        } else {
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) xv[k] = __ldg(xb + lane + k * 32);
#pragma unroll
            for (int32_t k = 0; k < 4; ++k)
                xv[4 + k] = __ldg(xb + 128 + lane + k * 32);
        }

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ6K& blk = rowp[r][bi];
                const float d = ch2f(blk.d);
#pragma unroll
                for (int32_t ib = 0; ib < 2; ++ib) {
                    const uint8_t* ql = blk.ql + ib * 64;
                    const uint8_t* qh = blk.qh + ib * 32;
                    const int8_t* sc = blk.scales + ib * 8;
                    const int32_t q1 = (ql[lane] & 0x0F) | (((qh[lane] >> 0) & 3) << 4);
                    const int32_t q2 = (ql[lane + 32] & 0x0F) | (((qh[lane] >> 2) & 3) << 4);
                    const int32_t q3 = (ql[lane] >> 4) | (((qh[lane] >> 4) & 3) << 4);
                    const int32_t q4 = (ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3) << 4);
                    const int32_t b4 = ib * 4;
                    // MODE 2/3 用常数代替 8 次 broadcast scale load
                    const float s0 = (MODE >= 2) ? 1.0f : static_cast<float>(sc[is + 0]);
                    const float s2 = (MODE >= 2) ? 2.0f : static_cast<float>(sc[is + 2]);
                    const float s4 = (MODE >= 2) ? 3.0f : static_cast<float>(sc[is + 4]);
                    const float s6 = (MODE >= 2) ? 4.0f : static_cast<float>(sc[is + 6]);
                    if (MODE == 3) {
                        acc[r][0] += d * (static_cast<float>(q1) + s0);
                        acc[r][1] += d * (static_cast<float>(q2) + s2);
                        acc[r][2] += d * (static_cast<float>(q3) + s4);
                        acc[r][3] += d * (static_cast<float>(q4) + s6);
                    } else {
                        acc[r][0] = fmaf(d * s0 * static_cast<float>(q1 - 32),
                                         xv[b4 + 0], acc[r][0]);
                        acc[r][1] = fmaf(d * s2 * static_cast<float>(q2 - 32),
                                         xv[b4 + 1], acc[r][1]);
                        acc[r][2] = fmaf(d * s4 * static_cast<float>(q3 - 32),
                                         xv[b4 + 2], acc[r][2]);
                        acc[r][3] = fmaf(d * s6 * static_cast<float>(q4 - 32),
                                         xv[b4 + 3], acc[r][3]);
                    }
                }
            }
        }
    }

    __shared__ float sred[WPR * R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        float a = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sred[warp * R + r] = a;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
        for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + threadIdx.x];
        y[row0 + threadIdx.x] = s;
    }
}

// ---- Q5_K ----
template <int WPR, int R>
__global__ __launch_bounds__(32 * WPR) void q5k(const BlockQ5K* __restrict__ w,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    const int32_t nblk = n_cols / 256;
    const int32_t nrow_here = min(R, n_rows - row0);
    if (nrow_here <= 0) return;

    const BlockQ5K* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nblk;

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;

    for (int32_t bi = warp; bi < nblk; bi += WPR) {
        const float* xb = x + static_cast<int64_t>(bi) * 256;
        float xv[8];
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[k] = __ldg(xb + lane + k * 32);
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) xv[4 + k] = __ldg(xb + 128 + lane + k * 32);

#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ5K& blk = rowp[r][bi];
                const float d = ch2f(blk.d);
                const float dmin = ch2f(blk.dmin);
                // 4 个 64 元素组，组内 lane 负责 l，各出 2 个值
#pragma unroll
                for (int32_t g = 0; g < 4; ++g) {
                    int sc1, m1, sc2, m2;
                    csm(2 * g + 0, blk.scales, &sc1, &m1);
                    csm(2 * g + 1, blk.scales, &sc2, &m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float m1f = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float m2f = dmin * static_cast<float>(m2);
                    const uint8_t qh = blk.qh[lane];
                    const uint8_t qs = blk.qs[g * 32 + lane];
                    const int32_t hi1 = (qh & (1u << (2 * g))) ? 16 : 0;
                    const int32_t hi2 = (qh & (2u << (2 * g))) ? 16 : 0;
                    const float v1 = d1 * static_cast<float>((qs & 0x0F) + hi1) - m1f;
                    const float v2 = d2 * static_cast<float>((qs >> 4) + hi2) - m2f;
                    acc[r][(2 * g) & 3] = fmaf(v1, xv[2 * g + 0], acc[r][(2 * g) & 3]);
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
        for (int32_t off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sred[warp * R + r] = a;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
        for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + threadIdx.x];
        y[row0 + threadIdx.x] = s;
    }
}

// ---- Q8_0：块只有 32 元素，一个 warp 覆盖一整块，lane 每块 1 个元素 ----
template <int WPR, int R>
__global__ __launch_bounds__(32 * WPR) void q8(const BlockQ8_0G* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               int32_t n_rows, int32_t n_cols) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t row0 = blockIdx.x * R;
    const int32_t nb = n_cols / 32;
    const int32_t nrow_here = min(R, n_rows - row0);
    if (nrow_here <= 0) return;

    const BlockQ8_0G* rowp[R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
        rowp[r] = w + static_cast<int64_t>(row0 + (r < nrow_here ? r : 0)) * nb;

    float acc[R][4];
#pragma unroll
    for (int32_t r = 0; r < R; ++r)
#pragma unroll
        for (int32_t a = 0; a < 4; ++a) acc[r][a] = 0.0f;

    for (int32_t bi = warp; bi < nb; bi += WPR) {
        const float xv = __ldg(x + static_cast<int64_t>(bi) * 32 + lane);
        const int32_t a4 = (bi & 3);
#pragma unroll
        for (int32_t r = 0; r < R; ++r) {
            if (r < nrow_here) {
                const BlockQ8_0G& b = rowp[r][bi];
                acc[r][a4] = fmaf(ch2f(b.d) * static_cast<float>(b.qs[lane]), xv,
                                  acc[r][a4]);
            }
        }
    }

    __shared__ float sred[WPR * R];
#pragma unroll
    for (int32_t r = 0; r < R; ++r) {
        float a = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sred[warp * R + r] = a;
    }
    __syncthreads();
    if (threadIdx.x < R && row0 + threadIdx.x < n_rows) {
        float s = 0.0f;
        for (int32_t wp = 0; wp < WPR; ++wp) s += sred[wp * R + threadIdx.x];
        y[row0 + threadIdx.x] = s;
    }
}

}  // namespace cand

// ---------------------------------------------------------------------------
// 候选 kernel 的调度（--sweep）
// ---------------------------------------------------------------------------
struct Variant {
    int wpr;
    int r;
    const char* tag;
};

const Variant kVariants[] = {
    {1, 1, "w1r1"},   {2, 1, "w2r1"},  {4, 1, "w4r1"},  {8, 1, "w8r1"},
    {16, 1, "w16r1"}, {1, 2, "w1r2"},  {2, 2, "w2r2"},  {4, 2, "w4r2"},
    {8, 2, "w8r2"},   {1, 4, "w1r4"},  {2, 4, "w2r4"},  {4, 4, "w4r4"},
};

#define CAN_V(W, R) \
    case ((W) * 100 + (R)): \
        return f(std::integral_constant<int, W>{}, std::integral_constant<int, R>{})

template <typename F>
cudaError_t dispatch_cand(int wpr, int r, F&& f) {
    switch (wpr * 100 + r) {
        CAN_V(1, 1);  CAN_V(2, 1);  CAN_V(4, 1);  CAN_V(8, 1);  CAN_V(16, 1);
        CAN_V(1, 2);  CAN_V(2, 2);  CAN_V(4, 2);  CAN_V(8, 2);
        CAN_V(1, 4);  CAN_V(2, 4);  CAN_V(4, 4);
        default: return cudaErrorInvalidValue;
    }
}

// host 参考实现：double 累加，只用来验证 decode 是否翻错（与 kernel 浮点次序无关）
double ref_row(const Case& c, const uint8_t* W, const float* x, int row) {
    const int nblk = c.n_in / block_elems(c.type);
    double acc = 0.0;
    if (c.type == kQ6K) {
        const auto* p = reinterpret_cast<const BlockQ6K*>(W) +
                        static_cast<int64_t>(row) * nblk;
        for (int bi = 0; bi < nblk; ++bi) {
            const auto& b = p[bi];
            const double d = h2f_host(b.d);
            for (int ib = 0; ib < 2; ++ib) {
                const uint8_t* ql = b.ql + ib * 64;
                const uint8_t* qh = b.qh + ib * 32;
                const int8_t* sc = b.scales + ib * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l >> 4;
                    const int q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                    const int q2 = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                    const int q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    const int q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                    const float* xb =
                        x + static_cast<int64_t>(bi) * 256 + ib * 128;
                    acc += d * sc[is + 0] * (q1 - 32) * xb[l + 0];
                    acc += d * sc[is + 2] * (q2 - 32) * xb[l + 32];
                    acc += d * sc[is + 4] * (q3 - 32) * xb[l + 64];
                    acc += d * sc[is + 6] * (q4 - 32) * xb[l + 96];
                }
            }
        }
    } else if (c.type == kQ5K) {
        const auto* p = reinterpret_cast<const BlockQ5K*>(W) +
                        static_cast<int64_t>(row) * nblk;
        for (int bi = 0; bi < nblk; ++bi) {
            const auto& b = p[bi];
            const double d = h2f_host(b.d);
            const double dmin = h2f_host(b.dmin);
            const float* xb = x + static_cast<int64_t>(bi) * 256;
            for (int g = 0; g < 8; ++g) {
                int sc = 0, m = 0;
                const uint8_t* q = b.scales;
                if (g < 4) {
                    sc = q[g] & 63;
                    m = q[g + 4] & 63;
                } else {
                    sc = (q[g + 4] & 0x0F) | ((q[g - 4] >> 6) << 4);
                    m = ((q[g + 4] >> 4) & 0x0F) | ((q[g] >> 6) << 4);
                }
                const double ds = d * sc;
                const double ms = dmin * m;
                const uint8_t* ql = b.qs + (g / 2) * 32;
                const bool high = (g % 2) != 0;
                for (int l = 0; l < 32; ++l) {
                    const int hi = (b.qh[l] & (1u << g)) ? 16 : 0;
                    const int qv = (high ? (ql[l] >> 4) : (ql[l] & 0x0F)) + hi;
                    acc += (ds * qv - ms) * xb[g * 32 + l];
                }
            }
        }
    } else if (c.type == kQ8_0) {
        const auto* p = reinterpret_cast<const BlockQ8_0G*>(W) +
                        static_cast<int64_t>(row) * nblk;
        for (int bi = 0; bi < nblk; ++bi) {
            const auto& b = p[bi];
            const double d = h2f_host(b.d);
            for (int i = 0; i < 32; ++i)
                acc += d * b.qs[i] * x[static_cast<int64_t>(bi) * 32 + i];
        }
    }
    return acc;
}

struct CliOpts {
    int device = -1;
    int iters = 20;
    int rounds = 5;
    bool sweep = false;
    bool verify = false;
    bool probe = false;
    std::string dump_dir;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CliOpts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : "0"; };
        if (a == "--device") o.device = std::atoi(next());
        else if (a == "--iters") o.iters = std::atoi(next());
        else if (a == "--rounds") o.rounds = std::atoi(next());
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--verify") o.verify = true;
        else if (a == "--dump") o.dump_dir = next();
        else if (a == "--probe") o.probe = true;
        else if (a == "-h" || a == "--help") {
            std::printf(
                "usage: diag_gemv_bench_cu [--device N] [--iters K] [--rounds K]\n"
                "                          [--sweep] [--verify] [--dump DIR]\n");
            return 0;
        } else {
            std::printf("unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device\n");
        return 1;
    }
    // 默认挑空闲显存最多的卡（两张卡上可能都跑着别的东西）
    int dev = 0;
    if (o.device >= 0) {
        dev = o.device;
    } else {
        size_t best = 0;
        for (int i = 0; i < ndev; ++i) {
            cudaDeviceProp p{};
            size_t fr = 0, tot = 0;
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
            if (cudaSetDevice(i) != cudaSuccess) continue;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
            if (fr > best) { best = fr; dev = i; }
        }
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::printf("cudaSetDevice(%d) failed\n", dev);
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    size_t freeB = 0, totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    std::printf("\n=== GEMV benchmark (diag_gemv_bench_cu) ===\n");
    std::printf("device %d: %s  SM %d.%d  %d SM\n", dev, prop.name,
                prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("vram: free %.0f MiB / total %.0f MiB\n", freeB / 1048576.0,
                totalB / 1048576.0);
    std::printf("peak %.0f GB/s ; iters=%d rounds=%d (best round reported)\n",
                kPeakGBs, o.iters, o.rounds);
    if (freeB / 1048576.0 < 400.0) {
        std::printf("WARN: free vram < 400 MiB, allocation may fail\n");
    }

    // 先量这块卡的真实可达带宽，后面所有 GB/s 都要跟它比才有意义
    double peakGbs = 0.0;
    {
        const long long n4 = (32LL * 1024 * 1024) / 16;
        float4* src = nullptr;
        float* sink = nullptr;
        cudaMalloc(&src, static_cast<size_t>(n4) * 16);
        cudaMalloc(&sink, 4);
        cudaMemset(src, 0, static_cast<size_t>(n4) * 16);
        auto fn = [&]() {
            stream_read_kernel<<<2048, 256>>>(src, n4, sink);
            return cudaSuccess;
        };
        Stat st = timeit(fn, o.iters, o.rounds);
        const double mib = static_cast<double>(n4) * 16.0 / 1048576.0;
        peakGbs = mib * 1048576.0 / (st.best_ms * 1e6);
        std::printf("aligned stream read 32 MiB: %10.3f ms  %8.2f GB/s "
                    "(%.0f%% of 448)\n",
                    st.best_ms, peakGbs, peakGbs / kPeakGBs * 100.0);
        Stat stn = timeit(
            [&]() {
                nop_kernel<<<1, 32>>>();
                return cudaSuccess;
            },
            o.iters, o.rounds);
        std::printf("empty kernel launch:        %10.3f ms  (= %.1f us fixed "
                    "cost per launch)\n",
                    stn.best_ms, stn.best_ms * 1000.0);
        cudaFree(src);
        cudaFree(sink);
    }

    if (o.probe) {
        // 归因：Q6_K 5120x8192（wo_b），固定 WPR=4 R=1，逐个关掉一部分工作
        const Case pc{"wo_b", 5120, 8192, kQ6K};
        const size_t wb = weight_bytes(pc);
        void* dW = nullptr;
        float* dx = nullptr;
        float* dy = nullptr;
        cudaMalloc(&dW, wb);
        cudaMalloc(&dx, static_cast<size_t>(pc.n_in) * 4);
        cudaMalloc(&dy, static_cast<size_t>(pc.n_out) * 4);
        {
            std::vector<uint8_t> host(wb);
            g_rng = 0x243F6A8885A308D3ull;
            fill_q6k(host.data(), wb / sizeof(BlockQ6K));
            cudaMemcpy(dW, host.data(), wb, cudaMemcpyHostToDevice);
        }
        std::printf("\nprobe: Q6_K 5120x8192, WPR=4 R=1, 逐项关闭 (weight %.2f MiB)\n",
                    wb / 1048576.0);
        const char* pname[4] = {
            "full kernel          ",
            "x load -> const      ",
            "scale load -> const  ",
            "weights only (no x, no scale, no fma)"};
        for (int m = 0; m < 4; ++m) {
            auto fn = [&]() -> cudaError_t {
                const int grid = pc.n_out;
                switch (m) {
                    case 0: cand::q6k<4, 1, 0><<<grid, 128>>>(
                                static_cast<const BlockQ6K*>(dW), dx, dy, pc.n_out, pc.n_in); break;
                    case 1: cand::q6k<4, 1, 1><<<grid, 128>>>(
                                static_cast<const BlockQ6K*>(dW), dx, dy, pc.n_out, pc.n_in); break;
                    case 2: cand::q6k<4, 1, 2><<<grid, 128>>>(
                                static_cast<const BlockQ6K*>(dW), dx, dy, pc.n_out, pc.n_in); break;
                    default: cand::q6k<4, 1, 3><<<grid, 128>>>(
                                static_cast<const BlockQ6K*>(dW), dx, dy, pc.n_out, pc.n_in); break;
                }
                return cudaGetLastError();
            };
            fn();
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::printf("  %s launch failed\n", pname[m]);
                continue;
            }
            Stat st = timeit(fn, o.iters, o.rounds);
            const double mib = wb / 1048576.0;
            const double gbs = mib * 1048576.0 / (st.best_ms * 1e6);
            std::printf("  %s %8.3f ms  %8.2f GB/s\n", pname[m], st.best_ms, gbs);
        }
        cudaFree(dW);
        cudaFree(dx);
        cudaFree(dy);
    }

    float* g_sink = nullptr;
    cudaMalloc(&g_sink, 4);

    std::printf("\n%-7s %-6s %-16s %9s %10s %10s %10s %7s %10s\n", "case", "type",
                "shape", "MiB", "best_ms", "mean_ms", "GB/s", "%448",
                "flatGB/s");

    double tot = 0;
    for (const Case& c : kCases) {
        const size_t wb = weight_bytes(c);
        void* dW = nullptr;
        float* dx = nullptr;
        float* dy = nullptr;
        if (cudaMalloc(&dW, wb) != cudaSuccess) {
            std::printf("%-7s %-6s cudaMalloc W failed (%.1f MiB)\n", c.name,
                        tname(c.type), wb / 1048576.0);
            continue;
        }
        std::vector<uint8_t> host(wb);
        g_rng = 0x243F6A8885A308D3ull;   // 每个用例同一份权重
        const size_t nblocks =
            static_cast<size_t>(c.n_out) * c.n_in / block_elems(c.type);
        switch (c.type) {
            case kQ6K: fill_q6k(host.data(), nblocks); break;
            case kQ5K: fill_q5k(host.data(), nblocks); break;
            case kQ8_0: fill_q8_0(host.data(), nblocks); break;
            case kIQ1S: fill_iq1s(host.data(), nblocks); break;
        }
        cudaMemcpy(dW, host.data(), wb, cudaMemcpyHostToDevice);

        std::vector<float> hx(static_cast<size_t>(c.n_in));
        g_rng = 0x9E3779B97F4A7C15ull;
        for (auto& v : hx) v = rnd_unit();
        cudaMalloc(&dx, static_cast<size_t>(c.n_in) * 4);
        cudaMalloc(&dy, static_cast<size_t>(c.n_out) * 4);
        cudaMemcpy(dx, hx.data(), static_cast<size_t>(c.n_in) * 4,
                   cudaMemcpyHostToDevice);

        auto fn = [&]() { return run_case(c, dW, dx, dy, 0); };
        if (fn() != cudaSuccess) {
            std::printf("%-7s %-6s kernel failed: %s\n", c.name, tname(c.type),
                        cudaGetErrorString(cudaGetLastError()));
            cudaFree(dW); cudaFree(dx); cudaFree(dy);
            continue;
        }
        Stat st = timeit(fn, o.iters, o.rounds);
        const double mib = static_cast<double>(wb) / 1048576.0;
        const double gbs = mib * 1048576.0 / (st.best_ms * 1e6);
        tot += st.best_ms;
        // 同样的字节，用对齐 float4 顺序读一遍：这是该缓冲区的带宽上限
        double flat = 0.0;
        {
            const long long n4 = static_cast<long long>(wb / 16);
            auto fn2 = [&]() {
                stream_read_kernel<<<1024, 256>>>(
                    static_cast<const float4*>(dW), n4, g_sink);
                return cudaSuccess;
            };
            Stat st2 = timeit(fn2, o.iters, o.rounds);
            flat = mib * 1048576.0 / (st2.best_ms * 1e6);
        }
        std::printf("%-7s %-6s %5d x %-8d %9.2f %10.3f %10.3f %10.2f %6.1f%% "
                    "%10.2f\n",
                    c.name, tname(c.type), c.n_out, c.n_in, mib, st.best_ms,
                    st.mean_ms, gbs, gbs / kPeakGBs * 100.0, flat);

        if (o.verify && c.type != kIQ1S) {
            std::vector<float> hy(static_cast<size_t>(c.n_out));
            cudaMemcpy(hy.data(), dy, static_cast<size_t>(c.n_out) * 4,
                       cudaMemcpyDeviceToHost);
            double worst = 0.0;
            int worst_row = -1;
            const int rows[] = {0, 1, 17, 123};
            for (int r : rows) {
                if (r >= c.n_out) continue;
                const double ref = ref_row(c, host.data(), hx.data(), r);
                const double err = std::fabs(hy[r] - ref) /
                                   std::max(1e-9, std::fabs(ref));
                if (err > worst) { worst = err; worst_row = r; }
            }
            std::printf("        `- host ref: max rel err %.3e (row %d)\n",
                        worst, worst_row);
        }

        if (!o.dump_dir.empty()) {
            std::vector<float> hy(static_cast<size_t>(c.n_out));
            cudaMemcpy(hy.data(), dy, static_cast<size_t>(c.n_out) * 4,
                       cudaMemcpyDeviceToHost);
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/%s_%s_%dx%d.y.bin",
                          o.dump_dir.c_str(), c.name, tname(c.type), c.n_out,
                          c.n_in);
            FILE* f = std::fopen(path, "wb");
            if (f) {
                std::fwrite(hy.data(), 4, hy.size(), f);
                std::fclose(f);
                std::printf("        `- wrote %s\n", path);
            } else {
                std::printf("        `- write failed %s\n", path);
            }
        }

        if (o.sweep) {
            std::printf("        `- candidate (WPR,R) grid:\n");
            std::vector<float> hy(static_cast<size_t>(c.n_out));
            cudaMemcpy(hy.data(), dy, static_cast<size_t>(c.n_out) * 4,
                       cudaMemcpyDeviceToHost);
            for (const Variant& v : kVariants) {
                auto launch = [&](auto wc, auto rc) -> cudaError_t {
                    constexpr int W = decltype(wc)::value;
                    constexpr int R = decltype(rc)::value;
                    const int grid = (c.n_out + R - 1) / R;
                    const int thr = 32 * W;
                    switch (c.type) {
                        case kQ6K:
                            cand::q6k<W, R, 0><<<grid, thr>>>(
                                static_cast<const BlockQ6K*>(dW), dx, dy, c.n_out,
                                c.n_in);
                            break;
                        case kQ5K:
                            cand::q5k<W, R><<<grid, thr>>>(
                                static_cast<const BlockQ5K*>(dW), dx, dy, c.n_out,
                                c.n_in);
                            break;
                        case kQ8_0:
                            cand::q8<W, R><<<grid, thr>>>(
                                static_cast<const BlockQ8_0G*>(dW), dx, dy,
                                c.n_out, c.n_in);
                            break;
                        default:
                            return cudaErrorInvalidValue;
                    }
                    return cudaGetLastError();
                };
                if (dispatch_cand(v.wpr, v.r, launch) != cudaSuccess) {
                    std::printf("           %-6s n/a\n", v.tag);
                    continue;
                }
                Stat vs = timeit([&]() { dispatch_cand(v.wpr, v.r, launch); },
                                 o.iters, o.rounds);
                if (!vs.ok) continue;
                const double g2 = mib * 1048576.0 / (vs.best_ms * 1e6);
                std::vector<float> hy2(static_cast<size_t>(c.n_out));
                cudaMemcpy(hy2.data(), dy, static_cast<size_t>(c.n_out) * 4,
                           cudaMemcpyDeviceToHost);
                double wrel = 0.0, wabs = 0.0, rms = 0.0;
                size_t nbit = 0;
                for (size_t i = 0; i < hy.size(); ++i) {
                    const double d0 = std::fabs(
                        static_cast<double>(hy2[i]) - static_cast<double>(hy[i]));
                    const double den = std::fabs(static_cast<double>(hy[i]));
                    if (den > 1e-3) wrel = std::max(wrel, d0 / den);
                    wabs = std::max(wabs, d0);
                    rms += static_cast<double>(hy[i]) * hy[i];
                    if (hy2[i] == hy[i]) ++nbit;
                }
                rms = std::sqrt(rms / std::max<size_t>(1, hy.size()));
                std::printf("           %-6s %8.3f ms  %8.2f GB/s  %5.1f%%  "
                            "rel=%.1e abs/rms=%.1e bit=%.1f%%\n",
                            v.tag, vs.best_ms, g2, g2 / kPeakGBs * 100.0, wrel,
                            wabs / std::max(1e-30, rms),
                            100.0 * nbit / std::max<size_t>(1, hy.size()));
            }
        }

        cudaFree(dW);
        cudaFree(dx);
        cudaFree(dy);
    }

    // 极小形状：用来判断小用例是不是被启动/收尾固定开销卡住
    {
        const Case tiny{"floor", 512, 5120, kQ6K};
        void* dW = nullptr;
        float* dx = nullptr;
        float* dy = nullptr;
        const size_t wb = weight_bytes(tiny);
        cudaMalloc(&dW, wb);
        cudaMalloc(&dx, static_cast<size_t>(tiny.n_in) * 4);
        cudaMalloc(&dy, static_cast<size_t>(tiny.n_out) * 4);
        std::vector<uint8_t> host(wb);
        g_rng = 0x243F6A8885A308D3ull;
        fill_q6k(host.data(), wb / sizeof(BlockQ6K));
        cudaMemcpy(dW, host.data(), wb, cudaMemcpyHostToDevice);
        auto fn = [&]() { return run_case(tiny, dW, dx, dy, 0); };
        fn();
        Stat st = timeit(fn, o.iters, o.rounds);
        const double mib = static_cast<double>(wb) / 1048576.0;
        const double gbs = mib * 1048576.0 / (st.best_ms * 1e6);
        std::printf("%-7s %-6s %5d x %-8d %9.2f %10.3f %10.3f %10.2f %6.1f%%\n",
                    "floor", "Q6_K", tiny.n_out, tiny.n_in, mib, st.best_ms,
                    st.mean_ms, gbs, gbs / kPeakGBs * 100.0);
        std::printf("  (floor = wkv shape; 2.1 MiB is too small, this mostly\n"
                    "   reflects fixed launch/drain cost)\n");
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }

    if (g_sink) cudaFree(g_sink);
    std::printf("\ntotal (library dispatch, ms): %.3f\n", tot);
    std::printf("note: GB/s counts weight bytes only (x = n_in*4, L1/L2 resident).\n");
    return 0;
}
