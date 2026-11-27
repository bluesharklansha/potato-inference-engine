// ============================================================================
// test_gemv_qk.cpp -- Q6_K / Q5_K GPU GEMV 自检
//
// 核心验证：GPU 结果与 CPU 的 dequant_by_type + 点积一致（相对误差 < 1e-4）。
// 这保证 GPU 路径不引入数值偏差。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/gemv_qk.cuh"
#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

/// 用真实 GGUF 里的 Q6_K / Q5_K 张量测试
void test_real_tensor(const GgufLoader& loader, const char* name) {
    QuantWeight w;
    if (!weight_by_name(loader, name, &w)) {
        std::printf("  跳过（找不到 %s）\n", name);
        return;
    }
    std::printf("  %s: %lld -> %lld  type=%d\n", name,
                (long long)w.n_in, (long long)w.n_out, w.type_id);

    // 输入向量
    std::vector<float> x(static_cast<size_t>(w.n_in));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i * 37) % 101 - 50) * 0.01f;
    }

    // ---- CPU 参考 ----
    std::vector<float> y_cpu(static_cast<size_t>(w.n_out), 0.0f);
    std::vector<float> scratch;
    check(matvec_quant(w, x.data(), y_cpu.data(), &scratch), "CPU matvec");

    // ---- GPU ----
    const int64_t wbytes = w.row_bytes() * w.n_out;
    void* d_w = nullptr;
    void* d_x = nullptr;
    void* d_y = nullptr;
    cudaError_t e;
    e = cudaMalloc(&d_w, static_cast<size_t>(wbytes));
    if (e != cudaSuccess) { check(false, "cudaMalloc weights"); return; }
    e = cudaMalloc(&d_x, x.size() * sizeof(float));
    if (e != cudaSuccess) { cudaFree(d_w); check(false, "cudaMalloc x"); return; }
    e = cudaMalloc(&d_y, y_cpu.size() * sizeof(float));
    if (e != cudaSuccess) {
        cudaFree(d_w); cudaFree(d_x);
        check(false, "cudaMalloc y");
        return;
    }

    cudaMemcpy(d_w, w.data, static_cast<size_t>(wbytes), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    if (w.type_id == 14) {
        e = cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(d_w),
                           static_cast<const float*>(d_x),
                           static_cast<float*>(d_y),
                           static_cast<int32_t>(w.n_out),
                           static_cast<int32_t>(w.n_in));
    } else if (w.type_id == 13) {
        e = cuda::gemv_q5k(static_cast<const cuda::BlockQ5K*>(d_w),
                           static_cast<const float*>(d_x),
                           static_cast<float*>(d_y),
                           static_cast<int32_t>(w.n_out),
                           static_cast<int32_t>(w.n_in));
    } else {
        std::printf("  跳过（类型 %d 不适用）\n", w.type_id);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        return;
    }
    check(e == cudaSuccess, std::string("gemv 调用: ") + cudaGetErrorString(e));
    if (e != cudaSuccess) {
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        return;
    }
    cudaDeviceSynchronize();

    std::vector<float> y_gpu(static_cast<size_t>(w.n_out), 0.0f);
    cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);

    // ---- 比对 ----
    float max_rel = 0.0f;
    int32_t worst = -1;
    for (size_t i = 0; i < y_cpu.size(); ++i) {
        const float a = y_gpu[i];
        const float b = y_cpu[i];
        if (!std::isfinite(a)) {
            check(false, "GPU 输出含非有限值 @" + std::to_string(i));
            return;
        }
        const float denom = std::max(1e-6f, std::fabs(b));
        const float rel = std::fabs(a - b) / denom;
        if (rel > max_rel) {
            max_rel = rel;
            worst = static_cast<int32_t>(i);
        }
    }
    std::printf("    最大相对误差 %.3e (行 %d)\n", max_rel, worst);
    check(max_rel < 1e-4f, std::string("GPU 与 CPU 应一致，实际 ") +
                               std::to_string(max_rel));
}

void test_dequant_row(const GgufLoader& loader, const char* name) {
    QuantWeight w;
    if (!weight_by_name(loader, name, &w)) return;
    if (w.type_id != 14 && w.type_id != 13) return;

    const int32_t n = static_cast<int32_t>(w.n_in);

    // CPU 单行
    std::vector<float> row_cpu(static_cast<size_t>(n), 0.0f);
    check(dequant_row(w, 0, row_cpu.data()), "CPU dequant_row");

    // GPU 单行
    cuda::BlockQ6K* d_src = nullptr;
    float* d_dst = nullptr;
    const int64_t rb = w.row_bytes();
    cudaMalloc(&d_src, static_cast<size_t>(rb));
    cudaMalloc(&d_dst, static_cast<size_t>(n) * sizeof(float));
    cudaMemcpy(d_src, w.data, static_cast<size_t>(rb), cudaMemcpyHostToDevice);

    cudaError_t e;
    if (w.type_id == 14) {
        e = cuda::dequant_q6k_row(d_src, d_dst, n);
    } else {
        e = cuda::dequant_q5k_row(reinterpret_cast<cuda::BlockQ5K*>(d_src),
                                  d_dst, n);
    }
    check(e == cudaSuccess, std::string("dequant 调用: ") + cudaGetErrorString(e));
    if (e != cudaSuccess) { cudaFree(d_src); cudaFree(d_dst); return; }
    cudaDeviceSynchronize();

    std::vector<float> row_gpu(static_cast<size_t>(n), 0.0f);
    cudaMemcpy(row_gpu.data(), d_dst, static_cast<size_t>(n) * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(d_src);
    cudaFree(d_dst);

    float max_rel = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        const float a = row_gpu[static_cast<size_t>(i)];
        const float b = row_cpu[static_cast<size_t>(i)];
        if (!std::isfinite(a)) {
            check(false, "dequant 含非有限值");
            return;
        }
        const float denom = std::max(1e-6f, std::fabs(b));
        max_rel = std::max(max_rel, std::fabs(a - b) / denom);
    }
    std::printf("    %s 单行反量化最大相对误差 %.3e\n", name, max_rel);
    check(max_rel < 1e-5f, "单行反量化应几乎完全一致");
}

void test_sizes() {
    check(sizeof(cuda::BlockQ6K) == 210, "BlockQ6K 应为 210 字节");
    check(sizeof(cuda::BlockQ5K) == 176, "BlockQ5K 应为 176 字节");
}

void test_null_args() {
    check(cuda::gemv_q6k(nullptr, nullptr, nullptr, 1, 256) ==
              cudaErrorInvalidValue,
          "空指针应返回 InvalidValue");
    check(cuda::gemv_q5k(nullptr, nullptr, nullptr, 1, 256) ==
              cudaErrorInvalidValue,
          "空指针应返回 InvalidValue");
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== Q6_K / Q5_K GPU GEMV 自检 ===\n\n");

    int devs = 0;
    cudaGetDeviceCount(&devs);
    std::printf("可见设备 %d\n\n", devs);
    if (devs == 0) {
        std::printf("无 CUDA 设备\n");
        return 0;
    }
    cudaSetDevice(0);

    std::printf("[sizes]\n");     test_sizes();
    std::printf("[null args]\n"); test_null_args();

    if (argc >= 2) {
        GgufLoader loader;
        std::string err;
        std::vector<std::string> shards;
        for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);
        if (loader.open(shards, &err)) {
            std::printf("[real Q6_K]\n");
            test_real_tensor(loader, "blk.0.attn_q_a.weight");
            test_real_tensor(loader, "blk.0.attn_kv.weight");

            std::printf("[real Q5_K]\n");
            // 层 27+ 是 Q5_K，需要 part3
            test_real_tensor(loader, "blk.27.attn_q_a.weight");

            std::printf("[dequant row]\n");
            test_dequant_row(loader, "blk.0.attn_q_a.weight");
            test_dequant_row(loader, "blk.27.attn_q_a.weight");
        } else {
            std::printf("加载失败: %s\n", err.c_str());
        }
    } else {
        std::printf("（未给分片路径，跳过真实权重测试）\n");
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
