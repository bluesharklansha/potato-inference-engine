// 验证 IQ2_XXS 的 GPU GEMV 与 CPU 逐位一致
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/gemv_iq2.cuh"
#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

int g_fail = 0, g_pass = 0;
void check(bool c, const char* w) {
    if (c) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", w); }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3]}, &err)) return 1;

    // 层 30 的专家是全 IQ2_XXS
    const char* names[] = {"blk.30.ffn_gate_exps.weight",
                           "blk.30.ffn_down_exps.weight"};

    for (const char* nm : names) {
        QuantWeight w;
        if (!weight_by_name(loader, nm, &w)) {
            std::printf("  跳过 %s\n", nm);
            continue;
        }
        if (w.type_id != 16) {
            std::printf("  %s type=%d 不是 IQ2_XXS\n", nm, w.type_id);
            continue;
        }

        // 只测单专家（第 0 个），避免整张量 2.7 GB
        const int64_t rpe = w.n_out / 384;
        QuantWeight one = w;
        one.n_out = rpe;
        const int64_t bytes = w.row_bytes() * rpe;

        std::printf("%s: %lld -> %lld (单专家 %.2f MB)\n", nm,
                    (long long)one.n_in, (long long)one.n_out,
                    bytes / 1e6);

        std::vector<float> x(static_cast<size_t>(one.n_in));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>((i * 37) % 101 - 50) * 0.01f;
        }

        // CPU
        std::vector<float> y_cpu(static_cast<size_t>(rpe), 0.0f);
        std::vector<float> scratch;
        check(matvec_quant(one, x.data(), y_cpu.data(), &scratch), "CPU matvec");

        // GPU
        void* d_w = nullptr;
        void* d_x = nullptr;
        void* d_y = nullptr;
        cudaMalloc(&d_w, static_cast<size_t>(bytes));
        cudaMalloc(&d_x, x.size() * sizeof(float));
        cudaMalloc(&d_y, y_cpu.size() * sizeof(float));
        cudaMemcpy(d_w, w.data, static_cast<size_t>(bytes),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x.data(), x.size() * sizeof(float),
                   cudaMemcpyHostToDevice);

        cudaError_t e = cuda::gemv_iq2_xxs(
            static_cast<const cuda::BlockIQ2XXS*>(d_w),
            static_cast<const float*>(d_x), static_cast<float*>(d_y),
            static_cast<int32_t>(rpe), static_cast<int32_t>(one.n_in));
        check(e == cudaSuccess, "gemv_iq2_xxs 调用");
        if (e == cudaSuccess) cudaDeviceSynchronize();

        std::vector<float> y_gpu(static_cast<size_t>(rpe), 0.0f);
        cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);

        int diff = 0;
        for (size_t i = 0; i < y_cpu.size(); ++i) {
            if (std::memcmp(&y_gpu[i], &y_cpu[i], 4) != 0) ++diff;
        }
        std::printf("  逐位一致: %s (失配 %d / %zu)\n",
                    diff == 0 ? "是" : "否", diff, y_cpu.size());
        check(diff == 0, "IQ2_XXS GPU 与 CPU 应逐位一致");
    }

    // 单行反量化比对
    std::printf("\n单行反量化:\n");
    {
        QuantWeight w;
        if (weight_by_name(loader, "blk.30.ffn_gate_exps.weight", &w)) {
            const int32_t n = static_cast<int32_t>(w.n_in);
            std::vector<float> row_cpu(static_cast<size_t>(n), 0.0f);
            dequant_row(w, 0, row_cpu.data());

            const int64_t rb = w.row_bytes();
            void* d_src = nullptr;
            void* d_dst = nullptr;
            cudaMalloc(&d_src, static_cast<size_t>(rb));
            cudaMalloc(&d_dst, static_cast<size_t>(n) * sizeof(float));
            cudaMemcpy(d_src, w.data, static_cast<size_t>(rb),
                       cudaMemcpyHostToDevice);
            cuda::dequant_iq2_xxs_row(
                static_cast<const cuda::BlockIQ2XXS*>(d_src),
                static_cast<float*>(d_dst), n);
            cudaDeviceSynchronize();
            std::vector<float> row_gpu(static_cast<size_t>(n), 0.0f);
            cudaMemcpy(row_gpu.data(), d_dst,
                       static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyDeviceToHost);
            cudaFree(d_src);
            cudaFree(d_dst);

            int diff = 0;
            for (int32_t i = 0; i < n; ++i) {
                if (std::memcmp(&row_gpu[static_cast<size_t>(i)],
                                &row_cpu[static_cast<size_t>(i)], 4) != 0)
                    ++diff;
            }
            std::printf("  逐位一致: %s (失配 %d / %d)\n",
                        diff == 0 ? "是" : "否", diff, n);
            check(diff == 0, "单行反量化应逐位一致");
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
