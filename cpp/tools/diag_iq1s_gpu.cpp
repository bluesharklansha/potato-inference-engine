// ============================================================================
// diag_iq1s_gpu.cpp -- 验证 GPU 侧 IQ1_S 解码/GEMV 与 CPU 参考是否一致
//
// 背景：
//   IQ1_S 的错误网格曾经有三份独立实现：
//     1. cpp/src/dequant.cpp      dequant_iq1_s        （已改为 2048 项官方网格）
//     2. cpp/src/cpu_stream_iq1s.cpp kTernaryGridLocal （融合 GEMV，待修）
//     3. cpp/src/cuda/iq1s.cu     kTernaryGrid        （GPU GEMV，待验证）
//   而**实际热路径是 GPU**（[MOE] use_stream=1），所以必须证明 GPU 侧
//   解码出来的数和 CPU 参考逐位一致，否则「修了 dequant.cpp」对输出毫无影响。
//
// 本工具用真实 GGUF 权重做三路对照（同一个专家切片、同一个输入向量）：
//   A. CPU 参考    dequant_row()  逐行反量化 -> 标量点积
//   B. CPU 融合    iq1s_matvec_fused()        （cpu_stream_iq1s.cpp）
//   C. GPU         cuda::gemv_iq1s()          （src/cuda/iq1s.cu）
// 另有逐元素对照：dequant_row(CPU) vs cuda::dequant_iq1s_row(GPU)，
// 能直接指出第几个元素、哪一组的 grid 索引算错了。
//
// 注意 n_cols=5120 -> blocks_per_row=20 < 32，gemv_iq1s 走的是
// **warp 版 kernel**（gemv_iq1s_warp_kernel），这也正是运行时走的路径。
//
// 用法：
//   diag_iq1s_gpu <part1.gguf> [part2 ...] [--expert N] [--rows N] [--tensor NAME]
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/gemv_iq2.cuh"
#include "cuda/iq1s.cuh"
#include "cpu_stream.hpp"
#include "dequant.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

struct DiffStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t worst = 0;
    double corr = 0.0;
    size_t n_bad_1e4 = 0;
    size_t n = 0;
};

DiffStats diff(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s;
    s.n = a.size();
    double na = 0.0, nb = 0.0, nd = 0.0;
    double sa = 0.0, sb = 0.0, sab = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
        nd += d * d;
        sa += a[i];
        sb += b[i];
        sab += static_cast<double>(a[i]) * b[i];
        const double ad = std::fabs(d);
        if (ad > s.max_abs) { s.max_abs = ad; s.worst = i; }
        if (ad > 1e-4) ++s.n_bad_1e4;
    }
    s.rel_l2 = (nb > 0.0) ? std::sqrt(nd / nb) : std::sqrt(nd);
    // 皮尔逊相关（去均值）
    const double ma = sa / static_cast<double>(s.n);
    const double mb = sb / static_cast<double>(s.n);
    double ca = 0.0, cb = 0.0, cab = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double da = a[i] - ma, db = b[i] - mb;
        ca += da * da;
        cb += db * db;
        cab += da * db;
    }
    s.corr = (ca > 0.0 && cb > 0.0) ? cab / std::sqrt(ca * cb) : 0.0;
    return s;
}

void report(const char* what, const DiffStats& s) {
    std::printf(
        "  %-22s rel_L2=%.3e  max|d|=%.3e (idx %zu)  bad>1e-4=%zu/%zu  "
        "corr=%+.6f\n",
        what, s.rel_l2, s.max_abs, s.worst, s.n_bad_1e4, s.n, s.corr);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    int32_t expert = 0;
    int32_t n_rows_elems = 3;      // 逐元素对照的行数
    std::string tensor = "blk.0.ffn_gate_exps.weight";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--expert" && i + 1 < argc) {
            expert = std::atoi(argv[++i]);
        } else if (a == "--rows" && i + 1 < argc) {
            n_rows_elems = std::atoi(argv[++i]);
        } else if (a == "--tensor" && i + 1 < argc) {
            tensor = argv[++i];
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf(
            "用法: %s <part1.gguf> [part2 ...] [--expert N] [--rows N] "
            "[--tensor NAME]\n",
            argv[0]);
        return 2;
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("GGUF 打开失败: %s\n", err.c_str());
        return 1;
    }

    QuantWeight g;
    if (!weight_by_name(loader, tensor, &g)) {
        std::printf("找不到张量: %s\n", tensor.c_str());
        return 1;
    }
    std::printf("[张量] %s\n", tensor.c_str());
    std::printf("  n_in=%lld n_out=%lld type=%d row_bytes=%lld total=%lld MiB\n",
                static_cast<long long>(g.n_in), static_cast<long long>(g.n_out),
                g.type_id, static_cast<long long>(g.row_bytes()),
                static_cast<long long>(g.total_bytes() >> 20));

    if (g.type_id != 19 && g.type_id != 16) {
        std::printf("  !! 只支持 IQ1_S(19) 与 IQ2_XXS(16)，实际 type=%d\n",
                    g.type_id);
        return 1;
    }
    const int32_t blk_bytes = (g.type_id == 19) ? 50 : 66;

    // 3 维张量 (in, out_per_expert, n_experts) -> 切出第 expert 片
    constexpr int64_t kExperts = 384;
    if (g.n_out % kExperts != 0) {
        std::printf("  !! n_out 不能被 %lld 整除\n",
                    static_cast<long long>(kExperts));
        return 1;
    }
    QuantWeight e;
    if (!weight_by_name(loader, tensor, &e, expert)) {
        std::printf("  切片 expert=%d 失败\n", expert);
        return 1;
    }
    const int64_t rb = e.row_bytes();

    std::printf("[切片] expert=%d  行数=%lld  行字节=%lld\n", expert,
                static_cast<long long>(e.n_out), static_cast<long long>(rb));

    // ---- CUDA 初始化 ----
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("没有可用 CUDA 设备\n");
        return 1;
    }
    cudaSetDevice(0);
    char info[256] = {0};
    if (cuda::describe_device(0, info, sizeof(info) - 1)) {
        std::printf("[GPU] %s\n", info);
    }

    const int32_t n_cols = static_cast<int32_t>(e.n_in);
    const int32_t n_rows = static_cast<int32_t>(e.n_out);

    // ================= 0. 把专家切片搬到显存 =================
    //
    // 关键：cuda::gemv_iq1s / dequant_iq1s_row 的 weights 参数是
    // **显存指针**（引擎里由 expert_stream.cpp 的 cudaMemcpyAsync 负责搬）。
    // 传 host 指针会让 kernel 越界（实测：第一个调用不报错但结果是 0，
    // 随后整块上下文变成 illegal memory access）。
    void* d_w = nullptr;
    const int64_t slice_bytes = rb * static_cast<int64_t>(n_rows);
    {
        const cudaError_t ce =
            cudaMalloc(&d_w, static_cast<size_t>(slice_bytes));
        if (ce != cudaSuccess) {
            std::printf("  cudaMalloc 权重失败 (%lld MiB): %s\n",
                        static_cast<long long>(slice_bytes >> 20),
                        cudaGetErrorString(ce));
            return 1;
        }
        const cudaError_t ce2 =
            cudaMemcpy(d_w, e.data, static_cast<size_t>(slice_bytes),
                       cudaMemcpyHostToDevice);
        if (ce2 != cudaSuccess) {
            std::printf("  cudaMemcpy 权重失败: %s\n", cudaGetErrorString(ce2));
            return 1;
        }
        std::printf("[显存] 专家切片 %.2f MiB 已上传\n",
                    static_cast<double>(slice_bytes) / (1024.0 * 1024.0));
    }
    auto dev_row_ptr = [&](int32_t r) {
        return static_cast<const uint8_t*>(d_w) + static_cast<int64_t>(r) * rb;
    };
    // 按类型分派：IQ1_S -> gemv_iq1s，IQ2_XXS -> gemv_iq2_xxs
    auto gpu_dequant_row = [&](int32_t r, float* drow) -> cudaError_t {
        if (g.type_id == 19) {
            return cuda::dequant_iq1s_row(
                reinterpret_cast<const cuda::BlockIQ1S*>(dev_row_ptr(r)), drow,
                n_cols, 0);
        }
        return cuda::dequant_iq2_xxs_row(
            reinterpret_cast<const cuda::BlockIQ2XXS*>(dev_row_ptr(r)), drow,
            n_cols, 0);
    };
    auto gpu_gemv = [&](float* dx, float* dy) -> cudaError_t {
        if (g.type_id == 19) {
            cuda::GemvIq1sDesc desc;
            desc.weights = reinterpret_cast<const cuda::BlockIQ1S*>(d_w);
            desc.x = dx;
            desc.y = dy;
            desc.n_rows = n_rows;
            desc.n_cols = n_cols;
            return cuda::gemv_iq1s(desc, 0);
        }
        return cuda::gemv_iq2_xxs(
            reinterpret_cast<const cuda::BlockIQ2XXS*>(d_w), dx, dy, n_rows,
            n_cols, 0);
    };

    // ================= 1. 逐元素对照 =================
    std::printf("\n[1] 逐元素对照  dequant_row(CPU)  vs  GPU 单行反量化\n");
    {
        std::vector<float> cpu_row(static_cast<size_t>(n_cols), 0.0f);
        std::vector<float> gpu_row(static_cast<size_t>(n_cols), 0.0f);
        float* d_row = nullptr;
        if (cudaMalloc(&d_row, static_cast<size_t>(n_cols) * sizeof(float)) !=
            cudaSuccess) {
            std::printf("  cudaMalloc 失败\n");
            return 1;
        }
        int compared = 0;
        for (int32_t r = 0; r < n_rows_elems && r < n_rows; ++r) {
            if (!dequant_row(e, r, cpu_row.data())) {
                std::printf("  dequant_row(%d) 失败\n", r);
                break;
            }
            const cudaError_t ce = gpu_dequant_row(r, d_row);
            if (ce != cudaSuccess) {
                std::printf("  GPU 单行反量化失败: %s\n",
                            cudaGetErrorString(ce));
                break;
            }
            const cudaError_t se = cudaDeviceSynchronize();
            if (se != cudaSuccess) {
                std::printf("  同步失败: %s\n", cudaGetErrorString(se));
                break;
            }
            const cudaError_t ce3 =
                cudaMemcpy(gpu_row.data(), d_row,
                           static_cast<size_t>(n_cols) * sizeof(float),
                           cudaMemcpyDeviceToHost);
            if (ce3 != cudaSuccess) {
                std::printf("  D2H 失败: %s\n", cudaGetErrorString(ce3));
                break;
            }
            char tag[64];
            std::snprintf(tag, sizeof(tag), "row %d", r);
            report(tag, diff(cpu_row, gpu_row));
            ++compared;

            // 第一个不一致的元素单独打印，便于定位（组号 / grid 索引）
            for (int32_t i = 0; i < n_cols; ++i) {
                const double d = std::fabs(static_cast<double>(cpu_row[i]) -
                                           static_cast<double>(gpu_row[i]));
                if (d > 1e-6) {
                    const uint8_t* p = e.data + static_cast<int64_t>(r) * rb +
                                       (i / 256) * blk_bytes;
                    if (g.type_id == 19) {
                        uint16_t qh = 0;
                        std::memcpy(&qh, p + 34 + (i % 256) / 32 * 2, 2);
                        std::printf(
                            "      首个差异 i=%d (组=%d lane=%d) grid_idx=%d "
                            "dl_shift=%d sign_bit=%d : cpu=%.7f gpu=%.7f\n",
                            i, (i % 256) / 32, i % 32, qh & 0x7,
                            (qh >> 12) & 7, (qh >> 15) & 1, cpu_row[i],
                            gpu_row[i]);
                    } else {
                        std::printf("      首个差异 i=%d : cpu=%.7f gpu=%.7f\n",
                                    i, cpu_row[i], gpu_row[i]);
                    }
                    break;
                }
            }
        }
        cudaFree(d_row);
        if (compared == 0) std::printf("  没有可比对的行\n");
    }

    // ================= 2. GEMV 对照 =================
    std::printf("\n[2] GEMV 对照（输入向量 x 为固定种子的 [-1,1] 均匀分布）\n");
    std::vector<float> x(static_cast<size_t>(n_cols), 0.0f);
    {
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (auto& v : x) v = ud(rng);
    }

    // A. CPU 参考：逐行 dequant_row + 标量点积
    std::vector<float> y_ref(static_cast<size_t>(n_rows), 0.0f);
    {
        std::vector<float> row(static_cast<size_t>(n_cols), 0.0f);
        bool ok = true;
        for (int32_t r = 0; r < n_rows; ++r) {
            if (!dequant_row(e, r, row.data())) { ok = false; break; }
            double acc = 0.0;
            for (int32_t i = 0; i < n_cols; ++i) {
                acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
            }
            y_ref[static_cast<size_t>(r)] = static_cast<float>(acc);
        }
        if (!ok) {
            std::printf("  CPU 参考计算失败\n");
            return 1;
        }
    }
    std::printf("  CPU 参考完成（%d 行）\n", n_rows);

    // C. GPU
    std::vector<float> y_gpu(static_cast<size_t>(n_rows), 0.0f);
    {
        float* dx = nullptr;
        float* dy = nullptr;
        cudaMalloc(&dx, static_cast<size_t>(n_cols) * sizeof(float));
        cudaMalloc(&dy, static_cast<size_t>(n_rows) * sizeof(float));
        cudaMemcpy(dx, x.data(), static_cast<size_t>(n_cols) * sizeof(float),
                   cudaMemcpyHostToDevice);
        const cudaError_t ce = gpu_gemv(dx, dy);
        if (ce != cudaSuccess) {
            std::printf("  GPU gemv 失败: %s\n", cudaGetErrorString(ce));
            return 1;
        }
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::printf("  gemv 同步失败: %s\n", cudaGetErrorString(se));
            return 1;
        }
        const cudaError_t ce2 =
            cudaMemcpy(y_gpu.data(), dy,
                       static_cast<size_t>(n_rows) * sizeof(float),
                       cudaMemcpyDeviceToHost);
        if (ce2 != cudaSuccess) {
            std::printf("  gemv D2H 失败: %s\n", cudaGetErrorString(ce2));
            return 1;
        }
        cudaFree(dx);
        cudaFree(dy);
        if (g.type_id == 19) {
            std::printf("  GPU gemv 完成（IQ1_S, blocks_per_row=%d -> %s）\n",
                        n_cols / 256,
                        (n_cols / 256 < 32) ? "warp kernel" : "block kernel");
        } else {
            std::printf("  GPU gemv 完成（IQ2_XXS, blocks_per_row=%d）\n",
                        n_cols / 256);
        }
    }

    // B. CPU 融合 kernel（只有 IQ1_S 有融合实现）
    std::vector<float> y_fused(static_cast<size_t>(n_rows), 0.0f);
    const bool fused_ok =
        (g.type_id == 19) &&
        iq1s_matvec_fused(e, x.data(), y_fused.data(), 8);

    report("GPU  vs CPU参考", diff(y_ref, y_gpu));
    if (fused_ok) {
        report("融合 vs CPU参考", diff(y_ref, y_fused));
    } else {
        std::printf("  融合 vs CPU参考      跳过（iq1s_matvec_fused 返回 false）\n");
    }

    // 前几个值直接打印，肉眼可核
    std::printf("\n[3] 前 5 行点积对比\n");
    for (int32_t r = 0; r < 5 && r < n_rows; ++r) {
        std::printf("  row %4d : ref=%+.7f  gpu=%+.7f", r,
                    y_ref[static_cast<size_t>(r)], y_gpu[static_cast<size_t>(r)]);
        if (fused_ok) {
            std::printf("  fused=%+.7f", y_fused[static_cast<size_t>(r)]);
        }
        std::printf("\n");
    }

    // 结论行，便于脚本 grep
    const DiffStats dg = diff(y_ref, y_gpu);
    const bool gpu_ok = (dg.rel_l2 < 1e-5);
    std::printf("\n[结论] GPU: %s (rel_L2=%.3e)\n",
                gpu_ok ? "与 CPU 参考一致 ✓" : "与 CPU 参考不一致 ✗", dg.rel_l2);
    bool fused_ok_diff = true;
    if (fused_ok) {
        const DiffStats df = diff(y_ref, y_fused);
        fused_ok_diff = (df.rel_l2 < 1e-5);
        std::printf("[结论] 融合: %s (rel_L2=%.3e)\n",
                    fused_ok_diff ? "与 CPU 参考一致 ✓"
                                  : "与 CPU 参考不一致 ✗",
                    df.rel_l2);
    } else {
        std::printf("[结论] 融合: 未参与对照\n");
    }
    return (gpu_ok && fused_ok_diff) ? 0 : 1;
}
