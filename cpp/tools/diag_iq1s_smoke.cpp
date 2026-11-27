// ===========================================================================
// diag_iq1s_smoke.cpp —— IQ1_S GEMV 最小冒烟测试
//
// 目的：引擎里每个专家的 gate/up GEMV 都返回 cudaErrorIllegalAddress，
// 而错误是 sticky 的（一次失败之后整个上下文都失败）。这里用**全合成**
// 的显存 + 完全独立的 main，验证到底是 kernel 本身不能用，
// 还是引擎的数据/上下文被弄坏了。
// ===========================================================================
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cuda/iq1s.cuh"

using namespace dsv41;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "count");
    std::printf("devices: %d\n", ndev);

    for (int dev = 0; dev < ndev; ++dev) {
        ck(cudaSetDevice(dev), "setdev");
        cudaDeviceProp p{};
        ck(cudaGetDeviceProperties(&p, dev), "props");
        std::printf("\n== dev %d: %s ==\n", dev, p.name);

        const int32_t n_rows = 2304;    // gate/up 单专家行数
        const int32_t n_cols = 5120;
        const size_t wbytes = static_cast<size_t>(n_rows) * n_cols * 50 / 256;

        void* d_w = nullptr;
        float* d_x = nullptr;
        float* d_y = nullptr;
        ck(cudaMalloc(&d_w, wbytes), "malloc w");
        ck(cudaMalloc(&d_x, n_cols * sizeof(float)), "malloc x");
        ck(cudaMalloc(&d_y, n_rows * sizeof(float)), "malloc y");
        ck(cudaMemset(d_w, 0x5A, wbytes), "memset w");
        ck(cudaMemset(d_x, 0, n_cols * sizeof(float)), "memset x");
        ck(cudaMemset(d_y, 0, n_rows * sizeof(float)), "memset y");
        ck(cudaDeviceSynchronize(), "sync");

        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamDefault), "stream");

        // 1) 默认 NULL 流
        cuda::GemvIq1sDesc d;
        d.weights = static_cast<const cuda::BlockIQ1S*>(d_w);
        d.x = d_x;
        d.y = d_y;
        d.n_rows = n_rows;
        d.n_cols = n_cols;
        cudaError_t rc = cuda::gemv_iq1s(d, nullptr);
        std::printf("  gemv_iq1s(NULL 流): %d %s\n", (int)rc,
                    (rc == cudaSuccess) ? "ok" : cudaGetErrorName(rc));
        ck(cudaDeviceSynchronize(), "sync1");

        // 2) 自定义流
        rc = cuda::gemv_iq1s(d, st);
        std::printf("  gemv_iq1s(自定义流): %d %s\n", (int)rc,
                    (rc == cudaSuccess) ? "ok" : cudaGetErrorName(rc));
        ck(cudaStreamSynchronize(st), "sync2");

        // 3) 计时（event）
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "ev");
        ck(cudaEventCreate(&b), "ev");
        ck(cudaEventRecord(a, st), "rec");
        for (int i = 0; i < 50; ++i) cuda::gemv_iq1s(d, st);
        ck(cudaEventRecord(b, st), "rec");
        ck(cudaEventSynchronize(b), "evs");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b), "el");
        std::printf("  50 次 GEMV: %.3f ms 每次 (%.2f GB/s)\n", ms / 50.0,
                    static_cast<double>(wbytes) * 50 / (ms * 1e6));

        // 4) 结果是否合理（全 0 权重 x -> 0 附近）
        std::vector<float> y(n_rows);
        ck(cudaMemcpy(y.data(), d_y, n_rows * sizeof(float),
                      cudaMemcpyDeviceToHost), "d2h");
        double s = 0;
        for (float v : y) s += v;
        std::printf("  y 之和 = %.6f (样本 %.4f)\n", s, y[0]);

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
        cudaStreamDestroy(st);
    }
    std::printf("\n完成。\n");
    return 0;
}
