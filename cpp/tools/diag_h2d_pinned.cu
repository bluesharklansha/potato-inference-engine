// diag_h2d_pinned.cu -- 对比 pageable vs pinned 的 H2D 带宽
//
// 背景：实测专家搬运只有 1.05 GB/s（7.15 MiB / 6.833 ms），
// 而卡0 PCIe 标称 5.59 GB/s。怀疑是 pageable（分页）内存导致：
//   - cudaMemcpyAsync 对 pageable 内存实际上是同步的，无法和计算重叠
//   - 驱动必须先 stage 到内部 pinned 缓冲，速度掉到 ~1 GB/s
//
// 本工具测三种路径：
//   A. cudaMemcpyAsync  从 pageable（mmap 风格，用 malloc 模拟）
//   B. cudaMemcpyAsync  从 cudaHostAlloc 的 pinned 缓冲
//   C. 两步：memcpy pageable -> pinned，再 cudaMemcpyAsync pinned -> device
//
// 判据：如果 B 比 A 快 3 倍以上，就确认瓶颈是 pageable，
//       修法是加 pinned bounce buffer（C 路径）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

static double ms_since(clock_t t0) {
    return 1000.0 * static_cast<double>(clock() - t0) / CLOCKS_PER_SEC;
}

int main(int argc, char** argv) {
    const size_t kBytes = 8u << 20;   // 8 MiB，接近单专家 7.15 MiB
    const int kIter = 200;

    int dev = 0;
    if (argc > 1) dev = std::atoi(argv[1]);
    cudaSetDevice(dev);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("设备 %d: %s\n", dev, prop.name);
    std::printf("单次传输 %.2f MiB，迭代 %d 次\n\n",
                kBytes / 1048576.0, kIter);

    // pageable host 缓冲（模拟 mmap 的文件内存：普通可分页内存）
    std::vector<unsigned char> h_page(kBytes, 1);
    // pinned host 缓冲
    unsigned char* h_pin = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_pin), kBytes,
                      cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "cudaHostAlloc 失败\n");
        return 1;
    }
    std::memset(h_pin, 2, kBytes);

    void* d_buf = nullptr;
    if (cudaMalloc(&d_buf, kBytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc 失败\n");
        return 1;
    }

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // 预热
    cudaMemcpyAsync(d_buf, h_pin, kBytes, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    // ---- A: pageable ----
    clock_t t0 = clock();
    for (int i = 0; i < kIter; ++i) {
        cudaMemcpyAsync(d_buf, h_page.data(), kBytes, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
    }
    const double ms_page = ms_since(t0);

    // ---- B: pinned ----
    t0 = clock();
    for (int i = 0; i < kIter; ++i) {
        cudaMemcpyAsync(d_buf, h_pin, kBytes, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
    }
    const double ms_pin = ms_since(t0);

    // ---- C: 两步（pageable -> pinned -> device）----
    t0 = clock();
    for (int i = 0; i < kIter; ++i) {
        std::memcpy(h_pin, h_page.data(), kBytes);
        cudaMemcpyAsync(d_buf, h_pin, kBytes, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
    }
    const double ms_bounce = ms_since(t0);

    const double gb = kBytes / 1073741824.0;
    auto bw = [&](double ms) { return gb * kIter / (ms / 1000.0); };

    std::printf("%-34s %10s %10s %12s\n", "路径", "总 ms", "每 8MiB", "带宽 GB/s");
    std::printf("%s\n", std::string(72, '-').c_str());
    std::printf("%-34s %10.1f %10.3f %12.2f\n", "A pageable cudaMemcpyAsync",
                ms_page, ms_page / kIter, bw(ms_page));
    std::printf("%-34s %10.1f %10.3f %12.2f\n", "B pinned cudaMemcpyAsync",
                ms_pin, ms_pin / kIter, bw(ms_pin));
    std::printf("%-34s %10.1f %10.3f %12.2f\n",
                "C memcpy->pinned + H2D (bounce)", ms_bounce,
                ms_bounce / kIter, bw(ms_bounce));
    std::printf("\n");

    if (ms_page > 0 && ms_pin > 0) {
        std::printf("pinned 比 pageable 快 %.2f 倍\n", ms_page / ms_pin);
        std::printf("bounce 比 pageable 快 %.2f 倍\n", ms_page / ms_bounce);
    }
    std::printf("\n");

    // ---- D: 异步重叠能力测试 ----
    // pageable 的 cudaMemcpyAsync 是同步的，所以下面的"不 sync 连续发 N 次"
    // 在 pageable 下会退化成串行；pinned 下才能真正流水。
    const int kPipe = 16;
    t0 = clock();
    for (int i = 0; i < kIter; ++i) {
        cudaMemcpyAsync(d_buf, h_page.data(), kBytes, cudaMemcpyHostToDevice, st);
    }
    cudaStreamSynchronize(st);
    const double ms_page_pipe = ms_since(t0);

    t0 = clock();
    for (int i = 0; i < kIter; ++i) {
        cudaMemcpyAsync(d_buf, h_pin, kBytes, cudaMemcpyHostToDevice, st);
    }
    cudaStreamSynchronize(st);
    const double ms_pin_pipe = ms_since(t0);

    std::printf("=== 连续发 %d 次不中间 sync（测重叠能力）===\n", kIter);
    std::printf("  pageable: %.1f ms  (%.2f GB/s)\n", ms_page_pipe,
                bw(ms_page_pipe));
    std::printf("  pinned  : %.1f ms  (%.2f GB/s)\n", ms_pin_pipe,
                bw(ms_pin_pipe));
    std::printf("\n结论：\n");
    if (ms_page / ms_pin > 3.0 || ms_page_pipe / ms_pin_pipe > 3.0) {
        std::printf("  => pageable 是主要瓶颈，加 pinned bounce buffer 有明显收益\n");
    } else {
        std::printf("  => pageable 不是主要瓶颈，需另找原因\n");
    }

    cudaFree(d_buf);
    cudaFreeHost(h_pin);
    cudaStreamDestroy(st);
    return 0;
}
