// diag_h2d_small.cu -- 定位小传输慢的原因
//
// 已知：
//   8 MiB 从 malloc'd pageable 缓冲: 4.96 GB/s
//   2.3 MB 从 mmap'd GGUF 文件:      1.21 GB/s
//
// 两种可能：
//   A. 小传输的固定开销（每次 cudaMemcpy 有 ~1ms 启动成本）
//   B. mmap 文件页缺页（首次访问触发磁盘读/TLB miss）
//
// 本工具把 2.3 MB 从这些来源各测一遍：
//   1. mmap'd GGUF 原始指针（连续两次：冷/热）
//   2. malloc'd 缓冲（内容已 memcpy 过，保证在物理内存里）
//   3. pinned 缓冲
//   4. 同时测 2.3 MB / 8 MB / 32 MB 三种尺寸，看是否是"尺寸相关"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}

static void bench(const char* label, const void* src, size_t bytes, int N,
                  void* d_buf, cudaStream_t st, bool sync_each) {
    // 预热一次
    cudaMemcpyAsync(d_buf, src, bytes, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        cudaMemcpyAsync(d_buf, src, bytes, cudaMemcpyHostToDevice, st);
        if (sync_each) cudaStreamSynchronize(st);
    }
    if (!sync_each) cudaStreamSynchronize(st);
    const double ms = ms_since(t0) / N;
    const double gb = bytes / 1073741824.0;
    std::printf("  %-42s %8.3f ms  %7.2f GB/s\n", label, ms, gb / (ms / 1000.0));
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;

    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open 失败: %s\n", err.c_str());
        return 1;
    }

    QuantWeight gate;
    if (!weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &gate)) {
        std::printf("权重未找到\n");
        return 1;
    }

    // 单专家 gate 张量的字节数
    const int64_t per_expert = gate.total_bytes() / 384;
    std::printf("gate 总字节 %.2f MiB，单专家 %.3f MiB\n",
                gate.total_bytes() / 1048576.0, per_expert / 1048576.0);

    const uint8_t* mmap_ptr = gate.data;   // mmap 的文件内存

    const size_t kMax = 32u << 20;
    std::vector<unsigned char> h_malloc(kMax);
    unsigned char* h_pin = nullptr;
    cudaHostAlloc(reinterpret_cast<void**>(&h_pin), kMax, cudaHostAllocDefault);

    void* d_buf = nullptr;
    cudaMalloc(&d_buf, kMax);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    const size_t sizes[] = {static_cast<size_t>(per_expert), 8u << 20, 32u << 20};
    const char* size_name[] = {"single expert (2.3MiB)", "8 MiB", "32 MiB"};
    const int N = 50;

    for (int si = 0; si < 3; ++si) {
        const size_t bytes = sizes[si];
        std::printf("\n=== %s ===\n", size_name[si]);

        // 准备 malloc 缓冲（先 memcpy 一遍保证脏页落盘/在内存）
        std::memcpy(h_malloc.data(), mmap_ptr, bytes);
        std::memcpy(h_pin, mmap_ptr, bytes);

        std::printf("[每次 sync]\n");
        bench("mmap file (round 1, may fault)", mmap_ptr, bytes, N, d_buf, st, true);
        bench("mmap file (round 2, warm)", mmap_ptr, bytes, N, d_buf, st, true);
        bench("malloc buffer", h_malloc.data(), bytes, N, d_buf, st, true);
        bench("pinned buffer", h_pin, bytes, N, d_buf, st, true);

        std::printf("[不中间 sync（测流水）]\n");
        bench("mmap file", mmap_ptr, bytes, N, d_buf, st, false);
        bench("pinned buffer", h_pin, bytes, N, d_buf, st, false);
    }

    cudaFree(d_buf);
    cudaFreeHost(h_pin);
    cudaStreamDestroy(st);
    return 0;
}
