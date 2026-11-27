// ============================================================================
// test_iq2xs_gpu.cpp —— IQ2_XS / IQ2_S / IQ3_XXS 的 GPU GEMV 单元测试
//
// 判据（与 CPU 真值比）：
//   1. GPU GEMV 的每一行 ==「dequant_row（CPU 反量化）+ double 点积」，
//      L2 相对误差 < 1e-6
//   2. GPU 单行反量化（dequant_*_row）== CPU dequant_row，
//      L2 相对误差 < 1e-6（理论上逐位一致）
//
// 用法：
//   dsv41_iq2xs_test <shard1> [shard2 ...]
//   DSV41_TEST_GPU=N 选卡（默认 0）
//
// 权重直接取自模型里真实存在的专家张量：
//   blk.9.ffn_gate_exps  = IQ2_XS  (type 17)
//   blk.8.ffn_down_exps  = IQ2_S   (type 22)   <- 层 8 最早失败的那一块
//   blk.23.ffn_down_exps = IQ3_XXS (type 18)
// 名字找不到时按类型扫全表挑第一个专家张量。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/gemv_iq2.cuh"
#include "cuda/gemv_iq2.cuh"
#include "cuda/gemv_iq2xs.cuh"
#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

/// L2 相对误差
double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (den == 0.0) return num == 0.0 ? 0.0 : 1e30;
    return std::sqrt(num / den);
}

enum class Kind { IQ2XS, IQ2S, IQ3XXS, IQ2XXS };

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::IQ2XS: return "IQ2_XS (type 17)";
        case Kind::IQ2S: return "IQ2_S  (type 22)";
        case Kind::IQ3XXS: return "IQ3_XXS(type 18)";
        default: return "IQ2_XXS(type 16) [回归：已有类型]";
    }
}

int32_t kind_type(Kind k) {
    switch (k) {
        case Kind::IQ2XS: return 17;
        case Kind::IQ2S: return 22;
        case Kind::IQ3XXS: return 18;
        default: return 16;
    }
}

int64_t kind_block_bytes(Kind k) {
    switch (k) {
        case Kind::IQ2XS: return 74;
        case Kind::IQ2S: return 82;
        case Kind::IQ3XXS: return 98;
        default: return 66;
    }
}

/// 找一块该类型的专家张量：优先用写死的名字，找不到就按类型扫。
bool find_expert(GgufLoader& loader, Kind k, const char* preferred,
                 QuantWeight* out, std::string* name_out) {
    if (preferred != nullptr) {
        QuantWeight w;
        if (weight_by_name(loader, preferred, &w) &&
            w.type_id == kind_type(k)) {
            *out = w;
            *name_out = preferred;
            return true;
        }
    }
    for (const TensorRef& t : loader.all_tensors()) {
        if (t.type != static_cast<GgmlType>(kind_type(k))) continue;
        const std::string nm(t.name);
        if (nm.find("_exps") == std::string::npos) continue;
        QuantWeight w;
        if (weight_by_name(loader, nm, &w)) {
            *out = w;
            *name_out = nm;
            return true;
        }
    }
    return false;
}

/// 跑一个类型的全部检查
void run_kind(GgufLoader& loader, Kind k, const char* preferred, int gpu) {
    std::printf("\n=== %s ===\n", kind_name(k));
    QuantWeight w;
    std::string nm;
    if (!find_expert(loader, k, preferred, &w, &nm)) {
        std::printf("  (模型里没有该类型的专家张量，跳过)\n");
        return;
    }
    const int64_t rpe = w.n_out / 384;   // 单专家行数
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int64_t rb = w.row_bytes();
    const int64_t bytes = rb * rpe;
    std::printf("  %s  n_in=%lld  n_out=%lld (单专家 %lld 行, %.2f MB, 行字节 %lld)\n",
                nm.c_str(), (long long)w.n_in, (long long)rpe, (long long)rpe,
                static_cast<double>(bytes) / 1e6, (long long)rb);
    if (rb * 256 != n_in * kind_block_bytes(k)) {
        std::printf("  [警告] 行字节 %lld 与块结构不符（按 256 元素/块算应为 %lld）\n",
                    (long long)rb,
                    (long long)(n_in / 256 * kind_block_bytes(k)));
    }

    // x：确定性模式，避免全零/全一掩盖符号与网格错误
    std::vector<float> x(static_cast<size_t>(n_in));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(static_cast<int>((i * 37) % 101) - 50) * 0.01f;
    }

    // ---- CPU 真值：逐行 dequant_row + double 点积 ----
    std::vector<float> y_cpu(static_cast<size_t>(rpe), 0.0f);
    std::vector<float> row(static_cast<size_t>(n_in), 0.0f);
    bool cpu_ok = true;
    for (int64_t o = 0; o < rpe && cpu_ok; ++o) {
        if (!dequant_row(w, o, row.data())) {
            cpu_ok = false;
            break;
        }
        double acc = 0.0;
        for (int32_t i = 0; i < n_in; ++i) {
            acc += static_cast<double>(row[static_cast<size_t>(i)]) *
                   static_cast<double>(x[static_cast<size_t>(i)]);
        }
        y_cpu[static_cast<size_t>(o)] = static_cast<float>(acc);
    }
    check(cpu_ok, "CPU 反量化成功（type " +
                      std::to_string(kind_type(k)) + " 有 dequant 实现）");
    if (!cpu_ok) return;

    // ---- GPU ----
    cudaSetDevice(gpu);
    void* d_w = nullptr;
    void* d_x = nullptr;
    void* d_y = nullptr;
    if (cudaMalloc(&d_w, static_cast<size_t>(bytes)) != cudaSuccess ||
        cudaMalloc(&d_x, x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, y_cpu.size() * sizeof(float)) != cudaSuccess) {
        std::printf("  [FAIL] cudaMalloc 失败\n");
        ++g_fail;
        return;
    }
    cudaMemcpy(d_w, w.data, static_cast<size_t>(bytes),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    auto launch = [&](cudaStream_t st) -> cudaError_t {
        switch (k) {
            case Kind::IQ2XS:
                return cuda::gemv_iq2_xs(
                    static_cast<const cuda::BlockIQ2XS*>(d_w),
                    static_cast<const float*>(d_x),
                    static_cast<float*>(d_y), static_cast<int32_t>(rpe), n_in,
                    st);
            case Kind::IQ2S:
                return cuda::gemv_iq2_s(
                    static_cast<const cuda::BlockIQ2S*>(d_w),
                    static_cast<const float*>(d_x),
                    static_cast<float*>(d_y), static_cast<int32_t>(rpe), n_in,
                    st);
            case Kind::IQ3XXS:
                return cuda::gemv_iq3_xxs(
                    static_cast<const cuda::BlockIQ3XXS*>(d_w),
                    static_cast<const float*>(d_x),
                    static_cast<float*>(d_y), static_cast<int32_t>(rpe), n_in,
                    st);
            default:
                return cuda::gemv_iq2_xxs(
                    static_cast<const cuda::BlockIQ2XXS*>(d_w),
                    static_cast<const float*>(d_x),
                    static_cast<float*>(d_y), static_cast<int32_t>(rpe), n_in,
                    st);
        }
    };

    const cudaError_t e = launch(0);
    check(e == cudaSuccess,
          std::string("gemv 启动成功") +
              (e == cudaSuccess ? "" : std::string(": ") + cudaGetErrorString(e)));
    if (e != cudaSuccess) {
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
        return;
    }
    check(cudaDeviceSynchronize() == cudaSuccess, "kernel 执行无错误");

    std::vector<float> y_gpu(static_cast<size_t>(rpe), 0.0f);
    cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float),
               cudaMemcpyDeviceToHost);

    const double err = rel_l2(y_gpu, y_cpu);
    std::printf("  GEMV L2 相对误差 = %.3e\n", err);
    check(err < 1e-6, "GEMV 与 CPU 反量化+点积一致（<1e-6）");

    // 逐行反量化比对（第一行）
    {
        std::vector<float> dq_gpu(static_cast<size_t>(n_in), 0.0f);
        void* d_src = nullptr;
        void* d_dst = nullptr;
        cudaMalloc(&d_src, static_cast<size_t>(rb));
        cudaMalloc(&d_dst, static_cast<size_t>(n_in) * sizeof(float));
        cudaMemcpy(d_src, w.data, static_cast<size_t>(rb),
                   cudaMemcpyHostToDevice);
        cudaError_t de = cudaErrorInvalidValue;
        switch (k) {
            case Kind::IQ2XS:
                de = cuda::dequant_iq2_xs_row(
                    static_cast<const cuda::BlockIQ2XS*>(d_src),
                    static_cast<float*>(d_dst), n_in);
                break;
            case Kind::IQ2S:
                de = cuda::dequant_iq2_s_row(
                    static_cast<const cuda::BlockIQ2S*>(d_src),
                    static_cast<float*>(d_dst), n_in);
                break;
            case Kind::IQ3XXS:
                de = cuda::dequant_iq3_xxs_row(
                    static_cast<const cuda::BlockIQ3XXS*>(d_src),
                    static_cast<float*>(d_dst), n_in);
                break;
            default:
                de = cuda::dequant_iq2_xxs_row(
                    static_cast<const cuda::BlockIQ2XXS*>(d_src),
                    static_cast<float*>(d_dst), n_in);
                break;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(dq_gpu.data(), d_dst,
                   static_cast<size_t>(n_in) * sizeof(float),
                   cudaMemcpyDeviceToHost);
        std::vector<float> dq_cpu(static_cast<size_t>(n_in), 0.0f);
        dequant_row(w, 0, dq_cpu.data());
        const double derr = rel_l2(dq_gpu, dq_cpu);
        int bit_diff = 0;
        for (int32_t i = 0; i < n_in; ++i) {
            if (std::memcmp(&dq_gpu[static_cast<size_t>(i)],
                            &dq_cpu[static_cast<size_t>(i)], 4) != 0) {
                ++bit_diff;
            }
        }
        std::printf("  单行反量化: err=%.3e  L2  err=%.3e  逐位失配 %d/%d\n",
                    derr,
                    derr, bit_diff, n_in);
        check(de == cudaSuccess && derr < 1e-6,
              "GPU 单行反量化与 CPU 一致（<1e-6）");
    }

    // ---- 计时（min-of-5，先空转 150 ms 升频）----
    {
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int i = 0; i < 30; ++i) launch(0);
        cudaDeviceSynchronize();
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            cudaEventRecord(a, 0);
            launch(0);
            cudaEventRecord(b, 0);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            if (ms < best) best = ms;
        }
        std::printf("  GEMV 耗时 %.3f ms（单专家 %.2f MB → %.1f GB/s）\n",
                    best, static_cast<double>(bytes) / 1e6,
                    static_cast<double>(bytes) / (best * 1e6));
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::printf("用法: %s <shard1.gguf> [shard2 ...]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);

    int gpu = 0;
    if (const char* g = std::getenv("DSV41_TEST_GPU")) gpu = std::atoi(g);
    int cnt = 0;
    cudaGetDeviceCount(&cnt);
    if (gpu >= cnt) {
        std::printf("没有设备 %d（共 %d 张）\n", gpu, cnt);
        return 1;
    }
    std::printf("设备 %d: ", gpu);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, gpu);
    std::printf("%s  SM %d.%d\n", prop.name, prop.major, prop.minor);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("分片 %d  张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    run_kind(loader, Kind::IQ2XS, "blk.9.ffn_gate_exps.weight", gpu);
    run_kind(loader, Kind::IQ2S, "blk.8.ffn_down_exps.weight", gpu);
    run_kind(loader, Kind::IQ3XXS, "blk.23.ffn_down_exps.weight", gpu);
    run_kind(loader, Kind::IQ2XXS, "blk.30.ffn_down_exps.weight", gpu);

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
