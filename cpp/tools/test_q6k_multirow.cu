// ============================================================================
//
//
//   wo_b  8192 -> 5120    nblk=32
//
// ============================================================================
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda/gemv_qk.cuh"

namespace {

using dsv41::cuda::BlockQ6K;

/// fp16 位模式 -> float，与 GPU 侧 q6_h2f 完全一致
float h2f_host(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = (frac != 0) ? std::nanf("") : INFINITY;
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, sizeof(v));
    }
    return sign ? -v : v;
}

double cpu_row_dot(const std::vector<BlockQ6K>& w, int64_t row, int32_t nblk,
                   const std::vector<float>& x) {
    double acc = 0.0;
    const BlockQ6K* rowp = w.data() + row * nblk;
    for (int32_t bi = 0; bi < nblk; ++bi) {
        const BlockQ6K& blk = rowp[bi];
        const double d = static_cast<double>(h2f_host(blk.d));
        const float* xb = x.data() + static_cast<int64_t>(bi) * 256;
        for (int32_t ib = 0; ib < 2; ++ib) {
            const uint8_t* ql = blk.ql + ib * 64;
            const uint8_t* qh = blk.qh + ib * 32;
            const int8_t* sc = blk.scales + ib * 8;
            const float* xbase = xb + ib * 128;
            for (int32_t l = 0; l < 32; ++l) {
                const int32_t is = l >> 4;
                const int32_t q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                const int32_t q2 =
                    (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                const int32_t q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                const int32_t q4 =
                    (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                acc += d * static_cast<double>(sc[is + 0]) *
                       static_cast<double>(q1 - 32) *
                       static_cast<double>(xbase[l + 0]);
                acc += d * static_cast<double>(sc[is + 2]) *
                       static_cast<double>(q2 - 32) *
                       static_cast<double>(xbase[l + 32]);
                acc += d * static_cast<double>(sc[is + 4]) *
                       static_cast<double>(q3 - 32) *
                       static_cast<double>(xbase[l + 64]);
                acc += static_cast<double>(sc[is + 6]) * d *
                       static_cast<double>(q4 - 32) *
                       static_cast<double>(xbase[l + 96]);
            }
        }
    }
    return acc;
}

bool test_shape(int32_t n_rows, int32_t n_cols, const char* label,
                int32_t n_check_rows) {
    std::printf("\n=== %s  (%d -> %d, nblk=%d) ===\n", label, n_cols, n_rows,
                n_cols / 256);

    const int32_t nblk = n_cols / 256;
    const int64_t n_blocks = static_cast<int64_t>(n_rows) * nblk;

    std::mt19937 rng(20261107u);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);

    std::vector<BlockQ6K> h_w(static_cast<size_t>(n_blocks));
    for (auto& b : h_w) {
        for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(byte_d(rng));
        for (int i = 0; i < 64; ++i) b.qh[i] = static_cast<uint8_t>(byte_d(rng));
        for (int i = 0; i < 16; ++i) {
            b.scales[i] = static_cast<int8_t>(byte_d(rng) - 128);
        }
        b.d = 0x2117;
    }
    std::vector<float> h_x(static_cast<size_t>(n_cols));
    for (auto& v : h_x) v = fd(rng);

    BlockQ6K* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_w, sizeof(BlockQ6K) * n_blocks);
    cudaMalloc(&d_x, static_cast<size_t>(n_cols) * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(n_rows) * sizeof(float));
    cudaMemcpy(d_w, h_w.data(), sizeof(BlockQ6K) * n_blocks,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(n_cols) * sizeof(float),
               cudaMemcpyHostToDevice);

    bool ok = true;
    if (dsv41::cuda::gemv_q6k(d_w, d_x, d_y, n_rows, n_cols, nullptr) !=
        cudaSuccess) {
        std::printf("  gemv : %s\n", cudaGetErrorString(cudaGetLastError()));
        ok = false;
    } else {
        cudaDeviceSynchronize();
        std::vector<float> h_y(static_cast<size_t>(n_rows), 0.0f);
        cudaMemcpy(h_y.data(), d_y, static_cast<size_t>(n_rows) * sizeof(float),
                   cudaMemcpyDeviceToHost);

        const int32_t nchk = (n_check_rows > 0) ? n_check_rows : n_rows;
        double max_rel = 0.0;
        int bad = 0;
        for (int32_t r = 0; r < nchk; ++r) {
            const double ref = cpu_row_dot(h_w, r, nblk, h_x);
            const double got = static_cast<double>(h_y[static_cast<size_t>(r)]);
            const double rel = std::fabs(got - ref) / (std::fabs(ref) + 1e-9);
            if (rel > max_rel) max_rel = rel;
            if (rel > 1e-4) ++bad;
        }
        std::printf("  :  %d ,  %.2e,  %d \n", nchk,
                    max_rel, bad);
        ok = (bad == 0);
    }

    const int64_t w_bytes = n_blocks * static_cast<int64_t>(sizeof(BlockQ6K));
    const int kRep = 20;
    for (int i = 0; i < 3; ++i) {
        dsv41::cuda::gemv_q6k(d_w, d_x, d_y, n_rows, n_cols, nullptr);
    }
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < kRep; ++i) {
        dsv41::cuda::gemv_q6k(d_w, d_x, d_y, n_rows, n_cols, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms_total = 0.0f;
    cudaEventElapsedTime(&ms_total, e0, e1);
    const double ms = static_cast<double>(ms_total) / kRep;
    const double gbs =
        static_cast<double>(w_bytes) / (ms * 1e-3) / (1024.0 * 1024.0 * 1024.0);
    std::printf("  : %.2f ms/, %.1f GiB , %.2f GB/s\n", ms,
                static_cast<double>(w_bytes) / (1024.0 * 1024.0 * 1024.0), gbs);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    return ok;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("GPU%d %s  SM %d.%d  %.1f GiB  %d SMs\n", dev, prop.name,
                prop.major, prop.minor,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                prop.multiProcessorCount);

    bool all = true;
    all &= test_shape(32768, 1280, "wq_b", 64);
    all &= test_shape(5120, 8192, "wo_b", 64);
    all &= test_shape(2304, 5120, "expert gate/up", 64);
    all &= test_shape(5120, 2304, "expert down", 64);

    std::printf("\n=== %s ===\n", all ? "" : "");
    return all ? 0 : 1;
}
