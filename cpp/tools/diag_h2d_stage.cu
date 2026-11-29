// diag_h2d_stage.cu -- 三条 H2D 路径的对比（专家尺寸的块）
//
// 目的：验证「mmap 直搬 vs 先 memcpy 到 pinned 再搬」哪个快。
//
// 背景：diag_h2d_small 实测 pinned 5.49 GB/s、mmap(pageable) 3.95 GB/s，
// 但真实推理里专家搬运只有 0.87~2.5 GB/s。pageable 内存要经过 CUDA 内部的
// pinned bounce buffer，这是一次隐式拷贝，和 DMA 串行。
//
// 三条路径：
//   A. mmap ──H2D──> VRAM                        （现状）
//   B. mmap ─CPU memcpy─> pinned ──H2D──> VRAM   （多一次拷贝，但 H2D 走全速）
//   C. pinned ──H2D──> VRAM                      （上界参考）
//
// 用真实 GGUF 里的专家张量做源，块大小 2.9 MiB（一个专家张量）。
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

static void chk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[CUDA] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string path;
    int dev = 0;
    int iters = 40;
    int64_t chunk = 2900000;   // 2.9 MiB，一个专家张量的量级
    int n_chunks = 64;         // 预取多少个不同位置（模拟不同专家）

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--path" && i + 1 < argc) {
            path = argv[++i];
        } else if (a == "--dev" && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            chunk = std::atoll(argv[++i]);
        } else if (a == "--nchunk" && i + 1 < argc) {
            n_chunks = std::atoi(argv[++i]);
        }
    }
    if (path.empty()) {
        std::fprintf(stderr,
                     "用法: %s --path <模型分片> [--dev N] [--iters N] "
                     "[--chunk 字节] [--nchunk N]\n",
                     argv[0]);
        return 2;
    }

    // ---- 打开并映射文件 ----
    // 不能用 fseek+ftell：Windows 上 long 是 32 位，36 GiB 的分片会溢成负数
    // （之前 pie_service.cpp 踩过同一个坑）。
    int64_t fsize = 0;
    {
        std::error_code ec;
        const auto n = std::filesystem::file_size(path, ec);
        if (ec || n == 0) {
            std::fprintf(stderr, "取不到文件大小 %s\n", path.c_str());
            return 1;
        }
        fsize = static_cast<int64_t>(n);
    }

    void* base = nullptr;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { std::fprintf(stderr, "CreateFile 失败\n"); return 1; }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) { std::fprintf(stderr, "CreateFileMapping 失败\n"); return 1; }
    base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (base == nullptr) { std::fprintf(stderr, "MapViewOfFile 失败\n"); return 1; }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    base = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { std::fprintf(stderr, "mmap 失败\n"); return 1; }
#endif

    chk(cudaSetDevice(dev), "cudaSetDevice");

    // ---- 落点：一块 8.7 MiB 显存（够放一个专家的 3 个张量）----
    const int64_t dst_bytes = chunk;
    void* d_dst = nullptr;
    chk(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc");

    // pinned 暂存环：n_chunks 个块，模拟「提前 memcpy 好一批」
    const int64_t pin_bytes = chunk * 2;
    void* h_pin = nullptr;
    chk(cudaMallocHost(&h_pin, pin_bytes), "cudaMallocHost");

    cudaStream_t st = nullptr;
    chk(cudaStreamCreate(&st), "cudaStreamCreate");

    // ---- 随机挑 n_chunks 个源偏移（跨整个文件，模拟不同专家）----
    std::vector<int64_t> offs;
    {
        unsigned s = 12345u;
        for (int i = 0; i < n_chunks; ++i) {
            s = s * 1103515245u + 12345u;
            const int64_t room = fsize - chunk - 1;
            if (room <= 4096) { offs.push_back(0); continue; }
            offs.push_back(static_cast<int64_t>(s % static_cast<unsigned>(room / 4096)) * 4096);
        }
    }

    auto run = [&](const char* name, bool stage) -> double {
        double best = 1e30;
        for (int it = 0; it < iters; ++it) {
            const int64_t off = offs[static_cast<size_t>(it) % offs.size()];
            const char* src = static_cast<const char*>(base) + off;
            const auto t0 = Clock::now();
            if (stage) {
                // B: mmap -> pinned (CPU memcpy) -> H2D
                std::memcpy(h_pin, src, static_cast<size_t>(chunk));
                chk(cudaMemcpyAsync(d_dst, h_pin, static_cast<size_t>(chunk),
                                    cudaMemcpyHostToDevice, st), "H2D(pinned)");
                chk(cudaStreamSynchronize(st), "sync");
            } else {
                // A/C: 直接从源 H2D
                chk(cudaMemcpyAsync(d_dst, src, static_cast<size_t>(chunk),
                                    cudaMemcpyHostToDevice, st), "H2D(src)");
                chk(cudaStreamSynchronize(st), "sync");
            }
            const double ms = ms_since(t0);
            if (ms < best) best = ms;
        }
        const double gbs = static_cast<double>(chunk) / (best * 1e6);
        std::printf("  %-34s %8.3f ms   %6.2f GB/s\n", name, best, gbs);
        return gbs;
    };

    std::printf("=== diag_h2d_stage ===\n");
    std::printf("文件 %s\n  大小 %.2f GiB   dev=%d  块 %.2f MiB  位置数 %d  iters %d\n\n",
                path.c_str(), static_cast<double>(fsize) / 1073741824.0, dev,
                static_cast<double>(chunk) / 1048576.0, n_chunks, iters);

    // 预热：把**全部**计时要用的源位置都拉进 RAM，并跑一遍完整 H2D。
    // 只预热前几个位置是不够的 —— 那会让后面的位置仍然是冷页，
    // 测出来的是「冷页速率」，不是稳态速率。
    {
        const auto t0 = Clock::now();
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < offs.size(); ++i) {
                const char* src = static_cast<const char*>(base) + offs[i];
                // 触碰首尾字节，确保这一块的页真的进来了
                volatile char c0 = src[0];
                volatile char c1 = src[chunk - 1];
                (void)c0; (void)c1;
                chk(cudaMemcpyAsync(d_dst, src, static_cast<size_t>(chunk),
                                    cudaMemcpyHostToDevice, st), "warmup");
                chk(cudaStreamSynchronize(st), "warmup sync");
            }
        }
        std::printf("预热完成：%zu 个位置 x 2 遍，耗时 %.1f ms\n\n",
                    offs.size(), ms_since(t0));
    }

    std::printf("路径对比（每块 %.2f MiB，取 %d 次最小）\n",
                static_cast<double>(chunk) / 1048576.0, iters);
    const double a = run("A. mmap 直搬", false);
    const double b = run("B. mmap->memcpy->pinned->H2D", true);
    std::printf("\n  B/A = %.2fx\n", b / a);

    std::printf(
        "\n结论口径：\n"
        "  如果 B 明显快于 A -> pageable 的 bounce buffer 是瓶颈，\n"
        "  解法是 CPU 侧先 memcpy 到 pinned 暂存环（可提前做、完全隐藏），\n"
        "  再从 pinned 搬——这就是「预读」该做的正确形态。\n");

    cudaFreeHost(h_pin);
    cudaFree(d_dst);
    cudaStreamDestroy(st);
    return 0;
}
