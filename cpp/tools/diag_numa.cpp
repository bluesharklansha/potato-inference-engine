// diag_numa.cpp -- 打印每张 GPU 的 NUMA 节点与 PCI 信息
//
// 为什么需要：双路 Xeon（2 个 NUMA 节点），跨节点访问内存会慢很多。
// 推理时 host 端缓冲（pinned、mmap 页）应尽量落在 GPU 所在节点的内存上。
//
// 用 cudaDeviceGetAttribute 的 cudaDevAttrHostNumaId（CUDA 11.0+）。
#include <cuda_runtime.h>

#include <cstdio>
#include <string>

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        std::printf("没有可用的 CUDA 设备\n");
        return 1;
    }

    std::printf("%-4s %-32s %-10s %-10s %-8s %s\n", "dev", "name", "NUMA", "PCI bus", "SMs",
                "memory");

    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;

        int numa = -1;
        // CUDA 11.0+ 的属性
        const cudaError_t e = cudaDeviceGetAttribute(
            &numa, cudaDevAttrHostNumaId, d);
        if (e != cudaSuccess) numa = -2;

        int pci_bus = -1, pci_dev = -1;
        cudaDeviceGetAttribute(&pci_bus, cudaDevAttrPciBusId, d);
        cudaDeviceGetAttribute(&pci_dev, cudaDevAttrPciDeviceId, d);

        std::printf("%-4d %-32s %-10s %02x:%02x      %-8d %zu MiB\n", d,
                    prop.name, (numa >= 0) ? std::to_string(numa).c_str()
                                           : ((numa == -2) ? "N/A" : "err"),
                    pci_bus, pci_dev, prop.multiProcessorCount,
                    prop.totalGlobalMem >> 20);
    }

    std::printf("\n=== 说明 ===\n");
    std::printf("  NUMA=-1 表示不在任何 NUMA 节点上（少见）\n");
    std::printf("  NUMA=N  表示该 GPU 挂在节点 N 上，host 内存应优先用该节点\n");
    std::printf("  双路 Xeon E5-2696 v3：节点 0 = CPU0 的 18 核，节点 1 = CPU1 的 18 核\n");
    return 0;
}
