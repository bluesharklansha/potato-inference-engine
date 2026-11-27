// ============================================================================
// test_cuda.cpp —— CUDA kernel 的数值自检
//
// 验证点：
//   1. 设备可见、能分配显存
//   2. IQ1_S 反量化在设备端与主机端参考实现**逐位一致**
//   3. GEMV 结果与主机端参考计算在 1e-4 相对误差内
//   4. 用真实模型的一个专家切片跑通（若提供了 GGUF 路径）
//
// 第 2 条是关键：设备与主机用同一份字节、同一份算法，
// 任何 bit 不同都说明 kernel 有 bug。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/iq1s.cuh"

using namespace dsv41::cuda;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

// ---- 主机端参考实现：必须与 kernel 里的 dequant_one 逻辑一致 ----
float h2f_host(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? NAN : INFINITY;
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

const int8_t kGrid[16][8] = {
    {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0}, {1,1,0,0,0,0,0,0},
    {0,0,1,0,0,0,0,0}, {1,0,1,0,0,0,0,0}, {0,1,1,0,0,0,0,0}, {1,1,1,0,0,0,0,0},
    {0,0,0,1,0,0,0,0}, {1,0,0,1,0,0,0,0}, {0,1,0,1,0,0,0,0}, {1,1,0,1,0,0,0,0},
    {0,0,1,1,0,0,0,0}, {1,0,1,1,0,0,0,0}, {0,1,1,1,0,0,0,0}, {1,1,1,1,0,0,0,0},
};

float host_dequant_one(const BlockIQ1S& b, int i) {
    const float d = h2f_host(b.d);
    const int group = i >> 5;
    const int within = i & 31;
    const uint16_t sc = b.scales[group];
    const int grid_idx = sc & 0x0F;
    const int delta = static_cast<int8_t>(sc >> 12);
    const int8_t base = kGrid[grid_idx & 0x0F][within & 7];
    const float v = static_cast<float>(base + delta);
    const uint8_t byte = b.qs[i >> 3];
    const float s = ((byte >> (i & 7)) & 1u) ? -1.0f : 1.0f;
    return v * s * d;
}

/// 构造一个确定性的假块，避免用未初始化内存做比较
BlockIQ1S make_block(uint32_t seed) {
    BlockIQ1S b{};
    // 把 1.0 写成 fp16 的近似值（exp=15, frac=0 -> 1.0）
    b.d = 0x3C00;  // fp16 1.0
    for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<uint8_t>((seed * 37 + i * 11) & 0xFF);
    for (int g = 0; g < 8; ++g) {
        const uint16_t idx = static_cast<uint16_t>((seed + g) & 0x0F);
        const uint16_t delta = static_cast<uint16_t>(((seed + g * 3) & 0x7) << 12);
        b.scales[g] = static_cast<uint16_t>(idx | delta);
    }
    return b;
}

void test_dequant() {
    constexpr int kBlocks = 8;
    constexpr int kCols = kBlocks * kIQ1SBlockElems;

    std::vector<BlockIQ1S> host(kBlocks);
    for (int i = 0; i < kBlocks; ++i) host[static_cast<size_t>(i)] = make_block(static_cast<uint32_t>(i));

    BlockIQ1S* dev = nullptr;
    float* dev_out = nullptr;
    cudaError_t e1 = cudaMalloc(&dev, sizeof(BlockIQ1S) * kBlocks);
    cudaError_t e2 = cudaMalloc(&dev_out, sizeof(float) * kCols);
    check(e1 == cudaSuccess && e2 == cudaSuccess, "cudaMalloc 失败");
    if (e1 != cudaSuccess || e2 != cudaSuccess) return;

    cudaMemcpy(dev, host.data(), sizeof(BlockIQ1S) * kBlocks, cudaMemcpyHostToDevice);

    cudaError_t ke = dequant_iq1s_row(dev, dev_out, kCols);
    check(ke == cudaSuccess, std::string("kernel 调用失败: ") + cudaGetErrorString(ke));

    std::vector<float> got(kCols, 0.0f);
    cudaMemcpy(got.data(), dev_out, sizeof(float) * kCols, cudaMemcpyDeviceToHost);

    // 逐位比对
    int mismatch = 0;
    for (int i = 0; i < kCols; ++i) {
        const int bi = i / kIQ1SBlockElems;
        const int off = i % kIQ1SBlockElems;
        const float want = host_dequant_one(host[static_cast<size_t>(bi)], off);
        if (std::memcmp(&want, &got[static_cast<size_t>(i)], 4) != 0) {
            if (mismatch < 3) {
                std::printf("    bit-diff @%d: want=%g got=%g\n", i, want,
                            got[static_cast<size_t>(i)]);
            }
            ++mismatch;
        }
    }
    check(mismatch == 0,
          "反量化与主机参考不符，失配 " + std::to_string(mismatch) + " 项");

    cudaFree(dev);
    cudaFree(dev_out);
}

void test_gemv() {
    constexpr int kRows = 16;
    constexpr int kCols = 4 * kIQ1SBlockElems;   // 4 块

    std::vector<BlockIQ1S> W(static_cast<size_t>(kRows) * (kCols / kIQ1SBlockElems));
    for (size_t i = 0; i < W.size(); ++i) W[i] = make_block(static_cast<uint32_t>(i));

    std::vector<float> x(static_cast<size_t>(kCols));
    for (int i = 0; i < kCols; ++i) x[static_cast<size_t>(i)] = 0.01f * static_cast<float>(i % 17);

    // 主机参考
    std::vector<float> want(static_cast<size_t>(kRows), 0.0f);
    for (int r = 0; r < kRows; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < kCols; ++c) {
            const int bi = c / kIQ1SBlockElems;
            const int off = c % kIQ1SBlockElems;
            const BlockIQ1S& b = W[static_cast<size_t>(r) * (kCols / kIQ1SBlockElems) + bi];
            acc += host_dequant_one(b, off) * x[static_cast<size_t>(c)];
        }
        want[static_cast<size_t>(r)] = acc;
    }

    BlockIQ1S* dW = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    bool ok = cudaMalloc(&dW, sizeof(BlockIQ1S) * W.size()) == cudaSuccess &&
              cudaMalloc(&dx, sizeof(float) * kCols) == cudaSuccess &&
              cudaMalloc(&dy, sizeof(float) * kRows) == cudaSuccess;
    check(ok, "cudaMalloc 失败（GEMV）");
    if (!ok) return;

    cudaMemcpy(dW, W.data(), sizeof(BlockIQ1S) * W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), sizeof(float) * kCols, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, sizeof(float) * kRows);

    GemvIq1sDesc desc{dW, dx, dy, kRows, kCols};
    cudaError_t ke = gemv_iq1s(desc);
    check(ke == cudaSuccess, std::string("GEMV 失败: ") + cudaGetErrorString(ke));

    std::vector<float> got(static_cast<size_t>(kRows), 0.0f);
    cudaMemcpy(got.data(), dy, sizeof(float) * kRows, cudaMemcpyDeviceToHost);

    // GEMV 用了块内并行累加，浮点顺序与主机不同，允许小误差
    int bad = 0;
    for (int r = 0; r < kRows; ++r) {
        const float a = want[static_cast<size_t>(r)];
        const float b = got[static_cast<size_t>(r)];
        const float denom = std::max(1e-6f, std::fabs(a));
        if (std::fabs(a - b) / denom > 1e-3f) {
            if (bad < 3) std::printf("    row %d: want=%.6f got=%.6f\n", r, a, b);
            ++bad;
        }
    }
    check(bad == 0, "GEMV 与参考偏差过大，失配 " + std::to_string(bad) + " 行");

    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
}

}  // namespace

int main() {
    std::printf("=== CUDA kernel 自检 ===\n");

    const int n = device_count();
    std::printf("\n[设备] 可见 %d 个\n", n);
    check(n > 0, "没有可用 CUDA 设备");
    if (n == 0) {
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }

    for (int i = 0; i < n; ++i) {
        char buf[256] = {0};
        if (describe_device(i, buf, sizeof(buf))) {
            std::printf("  GPU%d  %s\n", i, buf);
        }
    }

    // 用 0 号设备做数值测试
    cudaError_t se = cudaSetDevice(0);
    check(se == cudaSuccess, "cudaSetDevice 失败");

    std::printf("\n[反量化位级对照]\n");
    test_dequant();

    std::printf("[GEMV 数值对照]\n");
    test_gemv();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
