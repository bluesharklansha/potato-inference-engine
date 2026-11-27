// ============================================================================
// diag_engram_rt_gpu.cu —— Engram 若卸载到 GPU（RT Core 或其他）的最低成本
//
// RT Core 在这台机器上根本没有编译路径（无 OptiX SDK、无 VK_KHR_ray_query），
// 所以这里测的是**任何 GPU 方案的下界**：
//
//   1. 一次 kernel launch 要多久（本机 15.8~20.6 us）
//   2. 一次 6.9 KB H2D 要多久（PCIe 小包延迟）
//   3. 假设表能常驻，48 次随机取行 + 反量化在 GPU 上要多久
//      —— 但 48 个线程换不来任何并行度（decode 是单 token）
//
// 结论用这三者与 CPU 实测（diag_engram_rt）对比。
//
// 注意本机环境：
//   - 空闲时 SM 300 MHz，计时前必须空转 >= 150 ms 升频，否则摆 +-24%
//   - 单次 launch 15.8~20.6 us
// ============================================================================
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "engram.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

#define CK(x)                                                             \
    do {                                                                  \
        cudaError_t e_ = (x);                                             \
        if (e_ != cudaSuccess) {                                          \
            std::printf("CUDA 错误 %s:%d %s\n", __FILE__, __LINE__,        \
                        cudaGetErrorString(e_));                          \
            return 1;                                                     \
        }                                                                 \
    } while (0)

static constexpr int kRowBytes = 144;      // IQ4_NL 单行
static constexpr int kHeadDim = 256;
static constexpr int kCols = 24;           // 每层哈希列
static constexpr int kLayers = 2;

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}

// ---------------------------------------------------------------------------
// 空 kernel：测 launch 开销
// ---------------------------------------------------------------------------
__global__ void empty_kernel() {}

// ---------------------------------------------------------------------------
// 自旋 kernel：升频 + 用 clock64 反推 SM 频率
//   *out_cycles 会被写成实际循环消耗的时钟周期数
// ---------------------------------------------------------------------------
__global__ void spin_kernel(long long cycles, long long* out_cycles,
                            int* smid_out) {
    const long long t0 = clock64();
    long long acc = 0;
    while (clock64() - t0 < cycles) {
        acc += 1;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_cycles = clock64() - t0;
        int id = 0;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
        *smid_out = id;
    }
    if (acc == -1) __threadfence();
}

// ---------------------------------------------------------------------------
// GPU 端「取 48 行 + IQ4_NL 反量化」
//   rows: [n_tokens][kCols*2] 的绝对行号
//   每个线程处理一次取行（144 B -> 256 float）
//   用 kvalues_iq4nl 反量化（与 CPU 侧同表）
// ---------------------------------------------------------------------------
__constant__ float c_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f};

__global__ void gather_dequant_kernel(const unsigned char* __restrict__ table,
                                      const long long* __restrict__ rows,
                                      float* __restrict__ out, int n_lookup) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_lookup) return;
    const long long r = rows[gid];
    const unsigned char* src = table + r * kRowBytes;
    float* dst = out + static_cast<long long>(gid) * kHeadDim;
    // 8 个块，每块 32 权重：2 B scale + 16 B qs
    for (int blk = 0; blk < kHeadDim / 32; ++blk) {
        const unsigned char* p = src + blk * 18;
        const unsigned int h = static_cast<unsigned int>(p[0]) |
                               (static_cast<unsigned int>(p[1]) << 8);
        const float dv = __half2float(*reinterpret_cast<const __half*>(&h));
        for (int i = 0; i < 16; ++i) {
            const unsigned char q = p[2 + i];
            const int lo = q & 0xF, hi = (q >> 4) & 0xF;
            dst[blk * 32 + i * 2 + 0] = c_iq4nl[lo] * dv;
            dst[blk * 32 + i * 2 + 1] = c_iq4nl[hi] * dv;
        }
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int dev = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dev" && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else {
            shards.push_back(a);
        }
    }

    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("================================================================\n");
    std::printf(" 设备 %d: %s, SM %d.%d, %d SM, VRAM %.0f MiB\n", dev, prop.name,
                prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / 1048576.0);
    std::printf("================================================================\n");

    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    // =====================================================================
    // 0. 升频 + 实测 SM 频率
    // =====================================================================
    long long* d_cycles = nullptr;
    int* d_smid = nullptr;
    CK(cudaMalloc(&d_cycles, sizeof(long long)));
    CK(cudaMalloc(&d_smid, sizeof(int)));

    auto spin_ms = [&](double ms) {
        // 跑一个固定周期数的自旋 kernel，用 host 墙钟折算 SM 频率
        const long long cycles = 50LL * 1000 * 1000;   // 5e7 周期
        spin_kernel<<<1, 32, 0, st>>>(cycles, d_cycles, d_smid);
        CK(cudaStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        spin_kernel<<<1, 32, 0, st>>>(cycles, d_cycles, d_smid);
        CK(cudaStreamSynchronize(st));
        const double actual_ms = ms_since(t0);
        const double mhz = static_cast<double>(cycles) / (actual_ms / 1000.0) / 1e6;
        std::printf("  SM 频率（自旋测得）: %.0f MHz（%lld 周期 / %.2f ms）\n",
                    mhz, cycles, actual_ms);
        (void)ms;
    };

    std::printf("\n--- 升频（空转 >= 150 ms）---\n");
    {
        // 用 wall clock 控制的空转：连发多个自旋 kernel 直到 >= 200 ms
        auto t0 = std::chrono::steady_clock::now();
        while (ms_since(t0) < 220.0) {
            spin_kernel<<<prop.multiProcessorCount * 2, 256, 0, st>>>(
                30LL * 1000 * 1000, d_cycles, d_smid);
            CK(cudaStreamSynchronize(st));
        }
        std::printf("  已空转 %.0f ms\n", ms_since(t0));
    }
    spin_ms(50.0);

    // =====================================================================
    // 1. 空 kernel launch 开销
    // =====================================================================
    std::printf("\n================================================================\n");
    std::printf(" 1. kernel launch 开销\n");
    std::printf("================================================================\n");
    {
        // 背靠背（摊薄）
        const int N = 20000;
        empty_kernel<<<1, 32, 0, st>>>();
        CK(cudaStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) empty_kernel<<<1, 32, 0, st>>>();
        CK(cudaStreamSynchronize(st));
        const double amortized = ms_since(t0) / N * 1000.0;

        // 每次 sync（单次延迟，即「每 token 单独发一个 kernel」的真实成本）
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            auto t1 = std::chrono::steady_clock::now();
            const int M = 500;
            for (int i = 0; i < M; ++i) {
                empty_kernel<<<1, 32, 0, st>>>();
                CK(cudaStreamSynchronize(st));
            }
            const double us = ms_since(t1) / M * 1000.0;
            if (us < best) best = us;
        }
        std::printf("  背靠背（摊薄）       : %7.3f us/launch\n", amortized);
        std::printf("  每次同步（单次延迟） : %7.3f us/launch  <- 每 token 一个 kernel 的成本\n",
                    best);
    }

    // =====================================================================
    // 2. 小包 H2D 延迟（engram 真实尺寸）
    // =====================================================================
    std::printf("\n================================================================\n");
    std::printf(" 2. H2D 小包延迟（每 token 的 engram 字节数）\n");
    std::printf("================================================================\n");

    const size_t sz_row = static_cast<size_t>(kCols) * kRowBytes;          // 3456
    const size_t sz_both = 2 * sz_row;                                     // 6912
    const size_t sz_page = 2 * kCols * 4096;                               // 196608

    // 源：pinned 缓冲 + 真实 mmap 表
    const uint8_t* mmap_src = nullptr;
    GgufLoader loader;
    std::string err;
    if (!shards.empty() && loader.open(shards, &err)) {
        const TensorRef* t = loader.find("per_layer_token_embd.weight");
        if (t) {
            mmap_src = loader.data(*t);
            std::printf("  真实表 mmap: %lld 行, %.2f GiB\n",
                        (long long)t->shape[1], t->n_bytes / 1073741824.0);
        }
    } else {
        std::printf("  （未给分片，只用 pinned 源）\n");
    }

    unsigned char* h_pin = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_pin), sz_page,
                     cudaHostAllocDefault));
    std::memset(h_pin, 0x5A, sz_page);
    unsigned char* d_buf = nullptr;
    CK(cudaMalloc(&d_buf, sz_page));

    auto bench_h2d = [&](const char* label, const void* src, size_t bytes) -> double {
        // 预热
        for (int i = 0; i < 20; ++i) {
            if (cudaMemcpyAsync(d_buf, src, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
                return -1.0;
            if (cudaStreamSynchronize(st) != cudaSuccess) return -1.0;
        }
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            const int M = 300;
            for (int i = 0; i < M; ++i) {
                if (cudaMemcpyAsync(d_buf, src, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
                    return -1.0;
                if (cudaStreamSynchronize(st) != cudaSuccess) return -1.0;
            }
            const double us = ms_since(t0) / M * 1000.0;
            if (us < best) best = us;
        }
        std::printf("  %-34s %8zu B  %8.3f us/次\n", label, bytes, best);
        return best;
    };

    const double t_row_pin = bench_h2d("1 层 24 行 (pinned)", h_pin, sz_row);
    const double t_both_pin = bench_h2d("2 层 48 行 (pinned)", h_pin, sz_both);
    const double t_page_pin = bench_h2d("页粒度 48 页 (pinned)", h_pin, sz_page);
    double t_both_mmap = -1.0, t_page_mmap = -1.0;
    if (mmap_src) {
        t_both_mmap = bench_h2d("2 层 48 行 (真实 mmap 表)", mmap_src, sz_both);
        t_page_mmap = bench_h2d("页粒度 48 页 (真实 mmap 表)", mmap_src, sz_page);
    }
    (void)t_row_pin;

    // =====================================================================
    // 3. H2D 大块带宽（对照 5.6 GB/s）
    // =====================================================================
    std::printf("\n  H2D 大块带宽对照（验证卡0 5.6 GB/s）:\n");
    {
        const size_t big = 32u << 20;
        unsigned char* h_big = nullptr;
        unsigned char* d_big = nullptr;
        CK(cudaHostAlloc(reinterpret_cast<void**>(&h_big), big, cudaHostAllocDefault));
        CK(cudaMalloc(&d_big, big));
        std::memset(h_big, 1, big);
        for (int i = 0; i < 3; ++i) {
            CK(cudaMemcpyAsync(d_big, h_big, big, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));
        }
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            const int M = 20;
            for (int i = 0; i < M; ++i) {
                CK(cudaMemcpyAsync(d_big, h_big, big, cudaMemcpyHostToDevice, st));
            }
            CK(cudaStreamSynchronize(st));
            const double msx = ms_since(t0) / M;
            if (msx < best) best = msx;
        }
        std::printf("   32 MiB pinned: %.3f ms => %.2f GB/s\n", best,
                    big / 1073741824.0 / (best / 1000.0));
        cudaFree(d_big);
        cudaFreeHost(h_big);
    }

    // =====================================================================
    // 4. 假设表能常驻：GPU 上做 48 次取行 + 反量化
    // =====================================================================
    std::printf("\n================================================================\n");
    std::printf(" 3. 若表能常驻显存，GPU 取行 + 反量化的最好情况\n");
    std::printf("================================================================\n");
    {
        // 建一个 1 GiB 的「假表」，行号随机落在其中
        const size_t rows = (1ull << 30) / kRowBytes;
        unsigned char* d_table = nullptr;
        CK(cudaMalloc(&d_table, rows * kRowBytes));
        CK(cudaMemset(d_table, 0x11, rows * kRowBytes));
        std::printf("  假表: %.2f MiB, %zu 行（真表 103.00 GiB 装不进 8 GiB）\n",
                    rows * static_cast<double>(kRowBytes) / 1048576.0, rows);

        for (int n_tok : {1, 8, 64}) {
            const int n_lookup = n_tok * kCols * kLayers;
            std::vector<long long> h_rows(static_cast<size_t>(n_lookup));
            uint64_t s = 12345;
            for (int i = 0; i < n_lookup; ++i) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                h_rows[static_cast<size_t>(i)] = static_cast<long long>(s % rows);
            }
            long long* d_rows = nullptr;
            float* d_out = nullptr;
            CK(cudaMalloc(&d_rows, sizeof(long long) * n_lookup));
            CK(cudaMalloc(&d_out, sizeof(float) * kHeadDim * n_lookup));
            CK(cudaMemcpy(d_rows, h_rows.data(), sizeof(long long) * n_lookup,
                          cudaMemcpyHostToDevice));

            const int threads = 64;
            const int blocks = (n_lookup + threads - 1) / threads;
            gather_dequant_kernel<<<blocks, threads, 0, st>>>(d_table, d_rows,
                                                              d_out, n_lookup);
            CK(cudaStreamSynchronize(st));

            // 计时：包一个 kernel，非空
            double best = 1e30;
            for (int rep = 0; rep < 7; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                const int M = 200;
                for (int i = 0; i < M; ++i) {
                    gather_dequant_kernel<<<blocks, threads, 0, st>>>(
                        d_table, d_rows, d_out, n_lookup);
                }
                CK(cudaStreamSynchronize(st));
                const double us = ms_since(t0) / M * 1000.0;
                if (us < best) best = us;
            }
            std::printf("  %2d token (%4d 次取行, %3d blocks x %d): %8.3f us/次\n",
                        n_tok, n_lookup, blocks, threads, best);

            cudaFree(d_rows);
            cudaFree(d_out);
        }
        cudaFree(d_table);
    }

    // =====================================================================
    // 5. 汇总：GPU 方案的下界 vs CPU
    // =====================================================================
    std::printf("\n================================================================\n");
    std::printf(" 4. 下界汇总（每 token）\n");
    std::printf("================================================================\n");
    std::printf("  一次 6.9 KB H2D（pinned）        : %7.3f us\n", t_both_pin);
    std::printf("  一次 6.9 KB H2D + 一次 launch    : %7.3f us  (只搬表，还没算取行/反量化)\n",
                t_both_pin + 15.8);
    std::printf("  页粒度 196 KB H2D（pinned）      : %7.3f us\n", t_page_pin);
    if (t_both_mmap > 0)
        std::printf("  页粒度 196 KB H2D（真实 mmap）   : %7.3f us\n", t_page_mmap);
    std::printf("  ---- 与 CPU 实测对比见 diag_engram_rt 第 5 节 ----\n");

    cudaFree(d_buf);
    cudaFreeHost(h_pin);
    cudaFree(d_cycles);
    cudaFree(d_smid);
    cudaStreamDestroy(st);
    return 0;
}
