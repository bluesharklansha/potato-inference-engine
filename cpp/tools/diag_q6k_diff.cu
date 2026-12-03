// ============================================================================

//


// ============================================================================
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "cuda/gemv_qk.cuh"

namespace {

using dsv41::cuda::BlockQ6K;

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

double cpu_row(const std::vector<BlockQ6K>& w, int64_t row, int32_t nblk,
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
                acc += d * static_cast<double>(sc[is + 6]) *
                       static_cast<double>(q4 - 32) *
                       static_cast<double>(xbase[l + 96]);
            }
        }
    }
    return acc;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    int dev = 1;
    if (argc > 1) dev = std::atoi(argv[1]);
    cudaSetDevice(dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("GPU%d %s\n\n", dev, prop.name);


    struct Shape {
        int32_t rows;
        int32_t cols;
        const char* name;
    };
    const Shape shapes[] = {
        {32768, 1280, "wq_b"},
        {5120, 8192, "wo_b"},
        {2304, 5120, "expert gate/up"},
        {5120, 2304, "expert down"},
        {1280, 5120, "wq_a"},
        {512, 5120, "wkv"},
        {8192, 4096, "wo_a()"},
    };

    for (const auto& sh : shapes) {
        const int32_t nblk = sh.cols / 256;
        const int64_t n_blocks = static_cast<int64_t>(sh.rows) * nblk;

        std::mt19937 rng(20261107u);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> fd(-1.0f, 1.0f);

        std::vector<BlockQ6K> hw(static_cast<size_t>(n_blocks));
        for (auto& b : hw) {
            for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(bd(rng));
            for (int i = 0; i < 64; ++i) b.qh[i] = static_cast<uint8_t>(bd(rng));
            for (int i = 0; i < 16; ++i) {
                b.scales[i] = static_cast<int8_t>(bd(rng) - 128);
            }
            b.d = 0x2117;
        }
        std::vector<float> hx(static_cast<size_t>(sh.cols));
        for (auto& v : hx) v = fd(rng);

        BlockQ6K* dw = nullptr;
        float* dx = nullptr;
        float* dy = nullptr;
        cudaMalloc(&dw, sizeof(BlockQ6K) * n_blocks);
        cudaMalloc(&dx, static_cast<size_t>(sh.cols) * sizeof(float));
        cudaMalloc(&dy, static_cast<size_t>(sh.rows) * sizeof(float));
        cudaMemcpy(dw, hw.data(), sizeof(BlockQ6K) * n_blocks,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), static_cast<size_t>(sh.cols) * sizeof(float),
                   cudaMemcpyHostToDevice);

        dsv41::cuda::gemv_q6k(dw, dx, dy, sh.rows, sh.cols, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> hy(static_cast<size_t>(sh.rows));
        cudaMemcpy(hy.data(), dy, static_cast<size_t>(sh.rows) * sizeof(float),
                   cudaMemcpyDeviceToHost);


        double max_abs = 0.0, max_rel = 0.0;
        int32_t bad = 0;
        int32_t first_bad = -1;

        std::vector<int32_t> probe;
        for (int32_t r = 0; r < 16 && r < sh.rows; ++r) probe.push_back(r);
        for (int32_t r = (sh.rows > 16 ? sh.rows - 16 : 0); r < sh.rows; ++r) {
            probe.push_back(r);
        }
        for (int32_t i = 0; i < 32; ++i) {
            probe.push_back(static_cast<int32_t>(
                static_cast<int64_t>(i) * sh.rows / 32));
        }
        for (int32_t r : probe) {
            const double ref = cpu_row(hw, r, nblk, hx);
            const double got = static_cast<double>(hy[static_cast<size_t>(r)]);
            const double ae = std::fabs(got - ref);
            const double re = ae / (std::fabs(ref) + 1e-9);
            if (ae > max_abs) max_abs = ae;
            if (re > max_rel) max_rel = re;
            if (re > 1e-3) {
                ++bad;
                if (first_bad < 0) first_bad = r;
            }
        }
        std::printf("%-16s %5d x %5d  nblk=%2d   %.3e   %.2e  "
                    " %d %s\n",
                    sh.name, sh.rows, sh.cols, nblk, max_abs, max_rel, bad,
                    first_bad >= 0 ? (" (: " + std::to_string(first_bad) + ")").c_str()
                                   : "");

        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
    }
    return 0;
}
