// 测单专家 IQ1_S 的 GPU GEMV 速度，以及 ping-pong 搬运的实际收益
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/expert_mover.cuh"
#include "cuda/iq1s.cuh"
#include "expert_slice.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t)
        .count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2]}, &err)) return 1;

    // 层 0 的专家张量（全 IQ1_S）
    QuantWeight gate_exps, up_exps, down_exps;
    if (!weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &gate_exps))
        return 1;
    if (!weight_by_name(loader, "blk.0.ffn_up_exps.weight", &up_exps)) return 1;
    if (!weight_by_name(loader, "blk.0.ffn_down_exps.weight", &down_exps))
        return 1;

    const int64_t exp_bytes = gate_exps.total_bytes() / 384;
    std::printf("单专家字节: %lld (gate)\n", (long long)exp_bytes);
    std::printf("每层 7 专家 x 3 张量 = %lld 字节\n",
                (long long)(exp_bytes * 7 * 2 + exp_bytes * 7));

    // ---- CPU 单专家 ----
    std::printf("\n=== CPU 单专家 (按类型 19 IQ1_S) ===\n");
    {
        QuantWeight one = gate_exps;
        const int64_t rpe = gate_exps.n_out / 384;
        one.n_out = rpe;
        one.data = gate_exps.data;   // 第 0 个专家

        std::vector<float> x(static_cast<size_t>(one.n_in), 0.1f);
        std::vector<float> y(static_cast<size_t>(one.n_out), 0.0f);
        std::vector<float> scratch;
        const int reps = 2;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) matvec_quant(one, x.data(), y.data(), &scratch);
        std::printf("  5120->%lld: %.1f ms\n", (long long)one.n_out,
                    ms_since(t0) / reps);
    }

    // ---- GPU 单专家（常驻）----
    std::printf("\n=== GPU 单专家（整张量常驻太大了，只测 kernel 速度）===\n");
    {
        // 直接上传单个专家的 gate 到显存
        const int64_t rpe = gate_exps.n_out / 384;
        const int64_t rb = gate_exps.row_bytes();
        const int64_t bytes = rb * rpe;

        void* d_w = nullptr;
        if (cudaMalloc(&d_w, static_cast<size_t>(bytes)) != cudaSuccess) {
            std::printf("  cudaMalloc 失败\n");
            return 1;
        }
        cudaMemcpy(d_w, gate_exps.data, static_cast<size_t>(bytes),
                   cudaMemcpyHostToDevice);

        cuda::GemvIq1sDesc desc;
        desc.weights = static_cast<const cuda::BlockIQ1S*>(d_w);
        desc.n_rows = static_cast<int32_t>(rpe);
        desc.n_cols = static_cast<int32_t>(gate_exps.n_in);

        float* d_x = nullptr;
        float* d_y = nullptr;
        cudaMalloc(&d_x, static_cast<size_t>(gate_exps.n_in) * sizeof(float));
        cudaMalloc(&d_y, static_cast<size_t>(rpe) * sizeof(float));
        desc.x = d_x;
        desc.y = d_y;

        const int reps = 20;
        cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            cuda::gemv_iq1s(desc);
            cudaDeviceSynchronize();
        }
        const double ms = ms_since(t0) / reps;
        std::printf("  gemv_iq1s 5120->%lld: %.3f ms\n", (long long)rpe, ms);

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_y);
    }

    // ---- ExpertMover 搬运速度 ----
    std::printf("\n=== ExpertMover 搬运单专家 ===\n");
    {
        cuda::ExpertMover mover;
        const int64_t need = exp_bytes * 2;   // 两块，每块装 1 个专家
        if (mover.init(need, 0, &err)) {
            std::printf("  每块容量 %.2f MiB\n",
                        double(mover.slot_capacity()) / 1048576.0);

            cuda::MoveRequest req;
            req.src = gate_exps.data;
            req.bytes = exp_bytes;
            req.dst_offset = 0;

            const int reps = 5;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                mover.submit_current(&req, 1);
                mover.sync_io(&err);
            }
            std::printf("  提交+同步 1 个专家: %.2f ms\n",
                        ms_since(t0) / reps);
        }
    }

    std::printf("\n说明：若 GPU 单专家 <1ms 而 CPU 90ms，\n");
    std::printf("      把 720 次专家 matvec 搬上 GPU 可省约 %.0f 秒/Token\n",
                720 * 90.0 / 1000.0 * 0.9);
    return 0;
}
