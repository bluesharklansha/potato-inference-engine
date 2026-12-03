// ===========================================================================
// diag_moe_struct.cpp —— MoE 专家路径「结构开销」基准（不依赖 IQ1_S kernel）
//
// 背景：双卡时 moe_forward_token 走 use_mt 分支，每个专家都会执行
//     cudaSetDevice x2 → H2D gate/up/down → 3 次 GEMV → sync → D2H x2 → sync
//     → CPU swiglu → H2D act → GEMV down → sync → D2H out → sync
// 也就是**每专家 4 次 cudaStreamSynchronize + 2 次 cudaSetDevice + 3 次 D2H**。
// 240 个专家/token ⇒ 960 次同步、480 次切卡、720 次 D2H。
// 而单流的 forward_batch 是「整层 6 个专家全部入队，层末 1 次同步 + 1 次 D2H」。
//
// 本基准用**空 kernel** 代替 GEMV（GEMV 的真实耗时另算），把两者的
// 「结构开销」单独量出来：同样的搬运字节、同样的 kernel 数、同样的卡，
// 只是同步方式不同。
//
// 用法: diag_moe_struct.exe [--dev0 N] [--dev1 N] [--layers 40] [--per 6]
//        [--hit 0.262]
// ===========================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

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


struct Dev {
    int id = -1;
    cudaStream_t st = nullptr;
    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_out = nullptr;
    float* d_tmp = nullptr;
    uint8_t* h_w = nullptr;      // pinned
};

constexpr size_t kGate = 2304000;   // gate / up 单专家字节
constexpr size_t kDown = 2880000;   // down 单专家字节
constexpr int32_t kDim = 5120;
constexpr int32_t kInter = 2304;

/// use_mt 结构：逐专家 2 次 setdev + 3 次 H2D + 3 次 kernel + 4 次 sync + 3 次 D2H
double bench_per_expert(Dev& d, int lanes_experts, double hit) {
    ck(cudaSetDevice(d.id), "setdev");
    const double t0 = now_ms();
    for (int i = 0; i < lanes_experts; ++i) {
        // 与 ExpertStream::forward_gpu 一致：入口两次 cudaSetDevice
        ck(cudaSetDevice(d.id), "sd1");
        ck(cudaSetDevice(d.id), "sd2");

        const bool resident = (static_cast<double>(i) / lanes_experts) < hit;
        if (!resident) {
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kGate, cudaMemcpyHostToDevice, d.st),
               "h2d g");
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kGate, cudaMemcpyHostToDevice, d.st),
               "h2d u");
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kDown, cudaMemcpyHostToDevice, d.st),
               "h2d d");
        }
        // gate / up GEMV
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
        ck(cudaStreamSynchronize(d.st), "sync up");
        // D2H gate/up + sync
        ck(cudaMemcpyAsync(d.d_y, d.d_out, kInter * sizeof(float),
                           cudaMemcpyDeviceToHost, d.st), "d2h g");
        ck(cudaMemcpyAsync(d.d_y, d.d_out, kInter * sizeof(float),
                           cudaMemcpyDeviceToHost, d.st), "d2h u");
        ck(cudaStreamSynchronize(d.st), "sync d2h");
        // H2D act + down GEMV + sync + D2H + sync
        ck(cudaMemcpyAsync(d.d_x, d.h_w, kInter * sizeof(float),
                           cudaMemcpyHostToDevice, d.st), "h2d act");
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
        ck(cudaStreamSynchronize(d.st), "sync down");
        ck(cudaMemcpyAsync(d.d_out, d.d_out, kDim * sizeof(float),
                           cudaMemcpyDeviceToHost, d.st), "d2h out");
        ck(cudaStreamSynchronize(d.st), "sync out");
    }
    const double t1 = now_ms();
    return t1 - t0;
}

/// forward_batch 结构：整层全部入队，层末 1 次 sync + 1 次 D2H
double bench_batch(Dev& d, int n_experts, double hit) {
    ck(cudaSetDevice(d.id), "setdev");
    const double t0 = now_ms();
    ck(cudaSetDevice(d.id), "sd") ;   // 每层一次
    for (int k = 0; k < n_experts; ++k) {
        const bool resident = (static_cast<double>(k) / n_experts) < hit;
        if (!resident) {
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kGate, cudaMemcpyHostToDevice, d.st),
               "b h2d g");
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kGate, cudaMemcpyHostToDevice, d.st),
               "b h2d u");
            ck(cudaMemcpyAsync(d.d_w, d.h_w, kDown, cudaMemcpyHostToDevice, d.st),
               "b h2d d");
        }
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
        cudaMemsetAsync(d.d_out, 0, 64, d.st);
    }
    ck(cudaStreamSynchronize(d.st), "b sync");
    ck(cudaMemcpyAsync(d.d_out, d.d_out, kDim * sizeof(float),
                       cudaMemcpyDeviceToHost, d.st), "b d2h");
    ck(cudaStreamSynchronize(d.st), "b sync2");
    const double t1 = now_ms();
    return t1 - t0;
}

}  // namespace

int main(int argc, char** argv) {
    int dev0 = 0, dev1 = 1;
    int layers = 40;
    int per_layer = 6;
    double hit = 0.262;   // 常驻池 miss 比例（命中 73.8%）
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dev0") == 0 && i + 1 < argc) dev0 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dev1") == 0 && i + 1 < argc) dev1 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--per") == 0 && i + 1 < argc) per_layer = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--hit") == 0 && i + 1 < argc) hit = std::atof(argv[++i]);
    }

    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "count");
    std::printf("设备 %d 个，层 %d，每层专家 %d，miss 比例 %.1f%%\n", ndev, layers,
                per_layer, hit * 100.0);
    if (dev1 >= ndev) dev1 = dev0;

    Dev dv[2];
    dv[0].id = dev0;
    dv[1].id = dev1;
    for (int i = 0; i < 2; ++i) {
        if (i == 1 && dev1 == dev0) { dv[1] = dv[0]; break; }
        Dev& d = dv[i];
        ck(cudaSetDevice(d.id), "setdev");
        // 升频
        {
            void* p = nullptr;
            ck(cudaMalloc(&p, 64u << 20), "spin");
            const double s0 = now_ms();
            while (now_ms() - s0 < 300) {
                cudaMemset(p, 1, 64u << 20);
                cudaMemset(p, 0, 64u << 20);
            }
            ck(cudaDeviceSynchronize(), "spin sync");
            cudaFree(p);
        }
        ck(cudaStreamCreateWithFlags(&d.st, cudaStreamDefault), "stream");
        ck(cudaMalloc(&d.d_w, kDown), "d_w");
        ck(cudaMalloc(&d.d_x, kDim * sizeof(float)), "d_x");
        ck(cudaMalloc(&d.d_y, kInter * sizeof(float)), "d_y");
        ck(cudaMalloc(&d.d_out, kDim * sizeof(float)), "d_out");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&d.h_w), kDown,
                         cudaHostAllocDefault), "hostalloc");
        std::memset(d.h_w, 1, kDown);
    }

    const int experts_per_lane = per_layer / 2;
    const int total_experts = layers * per_layer;

    std::printf("\n=== A. use_mt 结构（逐专家 4 次 sync + 2 次 setdev + 3 次 D2H）===\n");
    // 两条 lane 并行（和引擎一样每卡一个线程），墙钟 = 从起跑到两线程都结束
    double a_wall = 0.0, ta = 0.0, tb = 0.0;
    {
        const double w0 = now_ms();
        if (dev1 != dev0) {
            std::thread t0([&]() { ta = bench_per_expert(dv[0], layers * experts_per_lane, hit); });
            std::thread t1([&]() { tb = bench_per_expert(dv[1], layers * experts_per_lane, hit); });
            t0.join();
            t1.join();
        } else {
            ta = bench_per_expert(dv[0], layers * experts_per_lane, hit);
        }
        a_wall = now_ms() - w0;
    }
    std::printf("  卡%d: %.1f ms   卡%d: %.1f ms  -> 并行墙钟 %.1f ms / token\n",
                dev0, ta, dev1, tb, a_wall);

    std::printf("\n=== B. forward_batch 结构（整层入队，层末 1 次 sync + 1 次 D2H）===\n");
    double bb0 = 0.0, bb1 = 0.0, half_wall = 0.0;
    {
        bb0 = bench_batch(dv[0], total_experts, hit);
        std::printf("  单卡跑全部 %d 个专家: %.1f ms / token\n", total_experts, bb0);
        if (dev1 != dev0) {
            bb1 = bench_batch(dv[1], total_experts, hit);
            std::printf("  另一卡同样跑全部: %.1f ms / token\n", bb1);
        }
        const double h0 = now_ms();
        double half0 = 0.0, half1 = 0.0;
        if (dev1 != dev0) {
            std::thread t0([&]() { half0 = bench_batch(dv[0], total_experts / 2, hit); });
            std::thread t1([&]() { half1 = bench_batch(dv[1], total_experts / 2, hit); });
            t0.join();
            t1.join();
        } else {
            half0 = bench_batch(dv[0], total_experts / 2, hit);
        }
        half_wall = now_ms() - h0;
        std::printf("  两卡各跑一半（并行）: %.1f ms / token\n", half_wall);
    }

    std::printf("\n=== 汇总（结构开销，不含 GEMV 真实算力）===\n");
    std::printf("  use_mt 逐专家   : %.1f ms/token\n", a_wall);
    std::printf("  batch 两卡分工  : %.1f ms/token\n", half_wall);
    std::printf("  batch 单卡全量  : %.1f ms/token\n", bb0);
    std::printf("  逐专家结构比 batch 多花 %.1f ms/token（同步/切卡/逐专家 D2H）\n",
                a_wall - half_wall);

    for (int i = 0; i < 2; ++i) {
        if (i == 1 && dev1 == dev0) break;
        cudaFree(dv[i].d_w);
        cudaFree(dv[i].d_x);
        cudaFree(dv[i].d_y);
        cudaFree(dv[i].d_out);
        cudaFreeHost(dv[i].h_w);
        cudaStreamDestroy(dv[i].st);
    }
    return 0;
}
