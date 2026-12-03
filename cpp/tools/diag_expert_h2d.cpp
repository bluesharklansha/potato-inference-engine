// ===========================================================================
// diag_expert_h2d.cpp —— 专家权重 H2D 传输效率独立基准（纯 host 代码）
//
// 目的：
//   1. 定量「引擎里那 240 次/token 的专家权重 H2D 到底该花多少 ms」；
//   2. 验证「碎片化 / 传输效率低」这个假设 —— 直接把 mmap 的 GGUF 文件页
//      拷到显存，测实际 GB/s，并和 pinned 堆 / 未 pin 堆 / 一次大拷贝对照。
//
// 用法：
//   diag_expert_h2d.exe <gguf 分片> [--dev N] [--tb BYTES] [--db BYTES]
//
// 计时原则：
//   * GPU 时间用 CUDA event 覆盖「整批」拷贝，不用 CPU 墙钟；
//   * 同时记 CPU 墙钟：从 pageable 内存发 cudaMemcpyAsync 时驱动要过中转
//     缓冲，调用线程可能被整段阻塞 —— 这在「逐专家同步」结构里是致命的。
//   * 每种模式抽一次做回读校验，证明拷贝真的发生了
//     （避免把「其实没做事」当成带宽很高）。
// ===========================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(
               clock::now().time_since_epoch())
        .count();
}

struct Span {
    cudaEvent_t a = nullptr, b = nullptr;
    void start() {
        if (a == nullptr) {
            ck(cudaEventCreate(&a), "ev a");
            ck(cudaEventCreate(&b), "ev b");
        }
        ck(cudaEventRecord(a), "rec a");
    }
    double stop_ms() {
        ck(cudaEventRecord(b), "rec b");
        ck(cudaEventSynchronize(b), "sync b");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        return ms;
    }
};

void spin_up(int dev, int ms) {
    ck(cudaSetDevice(dev), "setDevice spin");
    void* p = nullptr;
    ck(cudaMalloc(&p, 64u << 20), "spin malloc");
    ck(cudaMemset(p, 0, 64u << 20), "spin memset");
    ck(cudaDeviceSynchronize(), "spin sync");
    const double t0 = now_ms();
    while (now_ms() - t0 < ms) {
        cudaMemset(p, 1, 64u << 20);
        cudaMemset(p, 0, 64u << 20);
    }
    ck(cudaDeviceSynchronize(), "spin sync2");
    cudaFree(p);
}

struct Mapped {
    void* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map = nullptr;
#endif
};

Mapped mmap_ro(const char* path) {
    Mapped m;
#ifdef _WIN32
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "[FAIL] CreateFile %s\n", path);
        std::exit(2);
    }
    LARGE_INTEGER sz;
    GetFileSizeEx(h, &sz);
    m.h_file = h;
    m.size = static_cast<size_t>(sz.QuadPart);
    HANDLE hm = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) {
        std::fprintf(stderr, "[FAIL] CreateFileMapping\n");
        std::exit(2);
    }
    m.h_map = hm;
    m.base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (m.base == nullptr) {
        std::fprintf(stderr, "[FAIL] MapViewOfFile %lu\n", GetLastError());
        std::exit(2);
    }
#else
    int fd = open(path, O_RDONLY);
    struct stat st;
    fstat(fd, &st);
    m.size = static_cast<size_t>(st.st_size);
    m.base = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, fd, 0);
#endif
    return m;
}

constexpr double kPeak16 = 5.6;    // GB/s，x16 卡（引擎探测 5.5~5.7）
constexpr double kPeak8 = 2.95;    // GB/s，x8 卡（引擎探测 2.9~3.0）

void report(const char* tag, double bytes, double gpu_ms, double cpu_ms,
            int n, double peak) {
    const double gbps = bytes / (gpu_ms * 1e6);
    const double gbps_cpu = bytes / (cpu_ms * 1e6);
    std::printf("%-40s n=%3d %7.1f MiB | GPU %7.2f ms %6.2f GB/s (%3.0f%%) "
                "| CPU阻塞 %7.2f ms %6.2f GB/s\n",
                tag, n, bytes / 1048576.0, gpu_ms, gbps, 100.0 * gbps / peak,
                cpu_ms, gbps_cpu);
    std::fflush(stdout);
}

// src 里取 n 段 chunk 字节（stride 扫描），全部提交到 st 后一次同步
void bench(const char* tag, const uint8_t* src, size_t region, uint8_t* dst,
           size_t chunk, int n, cudaStream_t st, double peak) {
    if (region < chunk) {
        std::printf("  (源区域 %.1f MiB < 块 %.1f MiB，跳过 %s)\n",
                    region / 1048576.0, chunk / 1048576.0, tag);
        return;
    }
    const size_t max_off = region - chunk;
    const size_t stride = (n > 1) ? (max_off / static_cast<size_t>(n - 1)) : 0;

    ck(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyHostToDevice, st), "warm");
    ck(cudaStreamSynchronize(st), "warm sync");

    Span sp;
    sp.start();
    const double c0 = now_ms();
    for (int i = 0; i < n; ++i) {
        const size_t off = stride * static_cast<size_t>(i);
        ck(cudaMemcpyAsync(dst, src + off, chunk, cudaMemcpyHostToDevice, st),
           "cpp async");
    }
    const double c1 = now_ms();
    const double gpu = sp.stop_ms();
    ck(cudaStreamSynchronize(st), "tail sync");
    report(tag, static_cast<double>(chunk) * n, gpu, c1 - c0, n, peak);
}

// 每次拷贝后同步一次（模拟引擎「逐专家 4 次同步」的结构）
void bench_sync_each(const char* tag, const uint8_t* src, size_t region,
                     uint8_t* dst, size_t chunk, int n, cudaStream_t st,
                     double peak) {
    if (region < chunk) {
        std::printf("  (源区域不足，跳过 %s)\n", tag);
        return;
    }
    const size_t max_off = region - chunk;
    const size_t stride = (n > 1) ? (max_off / static_cast<size_t>(n - 1)) : 0;
    ck(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyHostToDevice, st), "warm2");
    ck(cudaStreamSynchronize(st), "warm2 sync");
    Span sp;
    sp.start();
    const double c0 = now_ms();
    for (int i = 0; i < n; ++i) {
        const size_t off = stride * static_cast<size_t>(i);
        ck(cudaMemcpyAsync(dst, src + off, chunk, cudaMemcpyHostToDevice, st),
           "cpp sync each");
        ck(cudaStreamSynchronize(st), "sync each");
    }
    const double c1 = now_ms();
    const double gpu = sp.stop_ms();
    report(tag, static_cast<double>(chunk) * n, gpu, c1 - c0, n, peak);
}

void bench_big_vs_split(const char* tag, const uint8_t* src, size_t region,
                        uint8_t* dst, size_t total, int n_split,
                        cudaStream_t st, double peak) {
    if (region < total) {
        std::printf("  (源区域 %.1f MiB < %.1f MiB，跳过 %s)\n",
                    region / 1048576.0, total / 1048576.0, tag);
        return;
    }
    ck(cudaMemcpyAsync(dst, src, total, cudaMemcpyHostToDevice, st), "warm big");
    ck(cudaStreamSynchronize(st), "warm big sync");
    {
        Span sp;
        sp.start();
        const double c0 = now_ms();
        for (int r = 0; r < 3; ++r) {
            ck(cudaMemcpyAsync(dst, src, total, cudaMemcpyHostToDevice, st), "big");
        }
        const double c1 = now_ms();
        const double gpu = sp.stop_ms();
        ck(cudaStreamSynchronize(st), "big sync");
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s 一次 %.0f MiB", tag,
                      total / 1048576.0);
        report(buf, static_cast<double>(total) * 3, gpu, c1 - c0, 3, peak);
    }
    {
        const size_t chunk = total / static_cast<size_t>(n_split);
        Span sp;
        sp.start();
        const double c0 = now_ms();
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < n_split; ++i) {
                ck(cudaMemcpyAsync(dst + static_cast<size_t>(i) * chunk,
                                   src + static_cast<size_t>(i) * chunk, chunk,
                                   cudaMemcpyHostToDevice, st), "split");
            }
        }
        const double c1 = now_ms();
        const double gpu = sp.stop_ms();
        ck(cudaStreamSynchronize(st), "split sync");
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s 拆 %d 份", tag, n_split);
        report(buf, static_cast<double>(chunk) * n_split * 3, gpu, c1 - c0,
               n_split * 3, peak);
    }
}

// 回读校验：证明拷贝真的发生了
void verify(const uint8_t* src, uint8_t* d_buf, size_t bytes, int dev) {
    ck(cudaSetDevice(dev), "verify setdev");
    std::vector<uint8_t> back(bytes);
    ck(cudaMemcpy(back.data(), d_buf, bytes, cudaMemcpyDeviceToHost),
       "verify d2h");
    const bool ok = std::memcmp(back.data(), src, bytes) == 0;
    std::printf("  [校验] 回读 %zu 字节与源%s\n", bytes, ok ? "一致" : "不一致!!");
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = nullptr;
    int dev = 0;
    size_t tb = 2304000;    // gate/up 单专家字节
    size_t db = 2880000;    // down 单专家字节
    size_t win = 256u << 20;   // 预热窗口（默认 256 MiB）
    bool cold = false;         // --cold: 跳过预热，直接测页冷 DMA
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dev") == 0 && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--tb") == 0 && i + 1 < argc) {
            tb = static_cast<size_t>(std::atoll(argv[++i]));
        } else if (std::strcmp(argv[i], "--db") == 0 && i + 1 < argc) {
            db = static_cast<size_t>(std::atoll(argv[++i]));
        } else if (std::strcmp(argv[i], "--win") == 0 && i + 1 < argc) {
            win = static_cast<size_t>(std::atoll(argv[++i])) << 20;
        } else if (std::strcmp(argv[i], "--cold") == 0) {
            cold = true;
        } else {
            path = argv[i];
        }
    }
    if (path == nullptr) {
        std::printf("用法: %s <gguf 分片> [--dev N] [--tb BYTES] [--db BYTES]\n",
                    argv[0]);
        return 1;
    }

    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "count");
    if (dev >= ndev) {
        std::fprintf(stderr, "[FAIL] 设备 %d 不存在\n", dev);
        return 2;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    const double peak_use = (dev == 0) ? kPeak16 : kPeak8;
    std::printf("设备 %d: %s SMs=%d | 百分比按 %.2f GB/s 折算\n", dev, prop.name,
                prop.multiProcessorCount, peak_use);

    Mapped m = mmap_ro(path);
    std::printf("mmap %s: %.2f MiB\n", path, m.size / 1048576.0);

    ck(cudaSetDevice(dev), "setdev");
    std::printf("空转升频 400 ms ...\n");
    spin_up(dev, 400);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    const size_t big = 60u << 20;
    void* d_buf = nullptr;
    ck(cudaMalloc(&d_buf, big), "malloc d_buf");

    // 取一个窗口做基准，并**先把它扫进系统内存**。
    //
    // 为什么要先扫：模型 217 GiB > 可用内存 194 GiB，文件页默认是冷的，
    // 直接按 stride 扫整条文件会让「H2D 带宽」变成「磁盘读带宽」。
    // 引擎的 670 ms 是在页热条件下测的，这里也必须页热。
    // 预扫耗时本身也打出来 —— 它就是页冷时每次 H2D 的真实代价。
    size_t region = cold ? std::min<size_t>(m.size - m.size / 2, win)
                         : std::min<size_t>(m.size - m.size / 2, win);
    uint8_t* s = static_cast<uint8_t*>(m.base) + m.size / 2;
    if (cold) {
        std::printf("--cold: 跳过预热，%.1f MiB 窗口按 stride 扫描（页冷）\n",
                    region / 1048576.0);
        std::fflush(stdout);
    } else {
        std::vector<uint8_t> tmp(2304000);
        size_t touched = 0;
        const double c0 = now_ms();
        while (touched + tmp.size() <= region) {
            std::memcpy(tmp.data(), s + touched, tmp.size());
            touched += tmp.size();
        }
        volatile uint8_t sink = tmp[0];
        (void)sink;
        const double c1 = now_ms();
        std::printf("预热窗口 %.1f MiB 系统内存读: %.2f ms -> %.2f GB/s%s\n",
                    region / 1048576.0, c1 - c0,
                    static_cast<double>(touched) / ((c1 - c0) * 1e6),
                    (c1 - c0) > 3000.0 ? " (页面是冷的：这就是磁盘/页缓存速度)"
                                       : " (页面已热)");
        std::fflush(stdout);
    }

    std::printf("\n=== 1. mmap 的 GGUF 文件页 -> 显存（引擎真实路径）===\n");
    bench("2.25 MiB(gate/up) x100 异步排队", s, region,
          static_cast<uint8_t*>(d_buf), tb, 100, st, peak_use);
    bench("2.88 MiB(down)    x100 异步排队", s, region,
          static_cast<uint8_t*>(d_buf), db, 100, st, peak_use);
    bench_sync_each("2.25 MiB x100 每次同步", s, region,
                    static_cast<uint8_t*>(d_buf), tb, 100, st, peak_use);
    bench_big_vs_split("mmap", s, region, static_cast<uint8_t*>(d_buf), big, 24,
                       st, peak_use);
    ck(cudaMemcpyAsync(d_buf, s, tb, cudaMemcpyHostToDevice, st), "v");
    ck(cudaStreamSynchronize(st), "v");
    verify(s, static_cast<uint8_t*>(d_buf), tb, dev);
    {
        std::vector<uint8_t> tmp(tb);
        const double c0 = now_ms();
        for (int i = 0; i < 100; ++i) {
            const size_t off = (region - tb) / 99 * static_cast<size_t>(i);
            std::memcpy(tmp.data(), s + off, tb);
        }
        const double c1 = now_ms();
        std::printf("%-40s       %7.1f MiB | 系统内存读 %7.2f ms %6.2f GB/s\n",
                    "同上但目标换成 CPU 内存（不走 PCIe）", tb * 100 / 1048576.0,
                    c1 - c0, static_cast<double>(tb) * 100 / ((c1 - c0) * 1e6));
    }

    std::printf("\n=== 2. 已 pin 的堆内存（cudaHostAlloc）-> 显存 ===\n");
    {
        void* hraw = nullptr;
        ck(cudaHostAlloc(&hraw, big, cudaHostAllocDefault), "hostAlloc");
        uint8_t* h = static_cast<uint8_t*>(hraw);
        std::memcpy(h, s, big);            // 内容取自真实 GGUF 页
        bench("2.25 MiB x100 异步排队", h, big, static_cast<uint8_t*>(d_buf), tb,
              100, st, peak_use);
        bench_sync_each("2.25 MiB x100 每次同步", h, big,
                        static_cast<uint8_t*>(d_buf), tb, 100, st, peak_use);
        bench_big_vs_split("pinned", h, big, static_cast<uint8_t*>(d_buf), big,
                           24, st, peak_use);
        ck(cudaMemcpyAsync(d_buf, h, tb, cudaMemcpyHostToDevice, st), "vp");
        ck(cudaStreamSynchronize(st), "vp sync");
        verify(h, static_cast<uint8_t*>(d_buf), tb, dev);
        cudaFreeHost(hraw);
    }

    std::printf("\n=== 3. 未 pin 的堆内存（malloc）-> 显存 ===\n");
    {
        uint8_t* h = static_cast<uint8_t*>(std::malloc(big));
        std::memcpy(h, s, big);
        bench("2.25 MiB x100 异步排队", h, big, static_cast<uint8_t*>(d_buf), tb,
              100, st, peak_use);
        bench_sync_each("2.25 MiB x100 每次同步", h, big,
                        static_cast<uint8_t*>(d_buf), tb, 100, st, peak_use);
        bench_big_vs_split("pageable", h, big, static_cast<uint8_t*>(d_buf), big,
                           24, st, peak_use);
        ck(cudaMemcpyAsync(d_buf, h, tb, cudaMemcpyHostToDevice, st), "vq");
        ck(cudaStreamSynchronize(st), "vq sync");
        verify(h, static_cast<uint8_t*>(d_buf), tb, dev);
        std::free(h);
    }

    std::printf("\n=== 4. 引擎真实形状：一层 6 专家 x 3 张量，逐专家一次同步 ===\n");
    {
        const int n_experts = 6;
        const size_t need = 2 * tb + db;
        if (region < static_cast<size_t>(n_experts) * need) {
            std::printf("  (文件区间不足 %.1f MiB，跳过)\n",
                        static_cast<double>(n_experts) * need / 1048576.0);
        } else {
            Span sp;
            sp.start();
            const double c0 = now_ms();
            size_t bytes = 0;
            for (int e = 0; e < n_experts; ++e) {
                const size_t off = need * static_cast<size_t>(e);
                ck(cudaMemcpyAsync(d_buf, s + off, tb, cudaMemcpyHostToDevice, st),
                   "e gate");
                ck(cudaMemcpyAsync(static_cast<uint8_t*>(d_buf) + tb, s + off + tb,
                                   tb, cudaMemcpyHostToDevice, st), "e up");
                ck(cudaMemcpyAsync(static_cast<uint8_t*>(d_buf) + 2 * tb,
                                   s + off + 2 * tb, db, cudaMemcpyHostToDevice,
                                   st), "e down");
                ck(cudaStreamSynchronize(st), "e sync");
                bytes += need;
            }
            const double c1 = now_ms();
            const double gpu = sp.stop_ms();
            report("一层 6 专家（每专家一次同步）", static_cast<double>(bytes), gpu,
                   c1 - c0, n_experts, peak_use);
            std::printf("  -> 全 miss 外推 40 层: %.0f ms/token\n", gpu / 1e3 * 40);
            std::printf("  -> 命中率 73.8%%: %.0f ms/token\n",
                        gpu / 1e3 * 40 * 0.262);
        }
    }

    cudaFree(d_buf);
    cudaStreamDestroy(st);
    std::printf("\n完成。\n");
    return 0;
}
