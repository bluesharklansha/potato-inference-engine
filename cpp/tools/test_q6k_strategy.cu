//
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cuda/gemv_qk.cuh"
#include "dequant.hpp"

using namespace dsv41;

namespace {

__device__ __forceinline__ float dh2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = (frac != 0) ? __int_as_float(0x7fffffff) : __int_as_float(0x7f800000);
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        v = __uint_as_float(bits);
    }
    return sign ? -v : v;
}

// ---------------------------------------------------------------------------
//
// ---------------------------------------------------------------------------
__global__ void q6k_dot_warp_per_block_a(const dsv41::cuda::BlockQ6K* __restrict__ blk_in,
                                         const float* __restrict__ x,
                                         float* __restrict__ out) {
    const int32_t lane = threadIdx.x & 31;
    const dsv41::cuda::BlockQ6K& blk = blk_in[0];
    const float d = dh2f(blk.d);

    double acc = 0.0;
    for (int32_t ib = 0; ib < 2; ++ib) {
        const uint8_t* ql = blk.ql + ib * 64;
        const uint8_t* qh = blk.qh + ib * 32;
        const int8_t* sc = blk.scales + ib * 8;
        const float* xbase = x + ib * 128;

        const int32_t l = lane;
        const int32_t is = l >> 4;
        const int32_t q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
        const int32_t q2 = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
        const int32_t q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        const int32_t q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);

        acc += static_cast<double>(d) * static_cast<double>(sc[is + 0]) *
               static_cast<double>(q1 - 32) * static_cast<double>(xbase[l + 0]);
        acc += static_cast<double>(d) * static_cast<double>(sc[is + 2]) *
               static_cast<double>(q2 - 32) *
               static_cast<double>(xbase[l + 32]);
        acc += static_cast<double>(d) * static_cast<double>(sc[is + 4]) *
               static_cast<double>(q3 - 32) *
               static_cast<double>(xbase[l + 64]);
        acc += static_cast<double>(d) * static_cast<double>(sc[is + 6]) *
               static_cast<double>(q4 - 32) *
               static_cast<double>(xbase[l + 96]);
    }

    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[0] = static_cast<float>(acc);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
__global__ void q6k_dot_lane_per_block(const dsv41::cuda::BlockQ6K* __restrict__ w,
                                       const float* __restrict__ x,
                                       float* __restrict__ out, int32_t nblk) {
    const int32_t lane = threadIdx.x & 31;
    double acc = 0.0;
    for (int32_t bi = lane; bi < nblk; bi += 32) {
        const dsv41::cuda::BlockQ6K& blk = w[bi];
        const float d = dh2f(blk.d);
        const float* xb = x + static_cast<int64_t>(bi) * 256;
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
                acc += static_cast<double>(d) * static_cast<double>(sc[is + 0]) *
                       static_cast<double>(q1 - 32) *
                       static_cast<double>(xbase[l + 0]);
                acc += static_cast<double>(d) * static_cast<double>(sc[is + 2]) *
                       static_cast<double>(q2 - 32) *
                       static_cast<double>(xbase[l + 32]);
                acc += static_cast<double>(d) * static_cast<double>(sc[is + 4]) *
                       static_cast<double>(q3 - 32) *
                       static_cast<double>(xbase[l + 64]);
                acc += static_cast<double>(d) * static_cast<double>(sc[is + 6]) *
                       static_cast<double>(q4 - 32) *
                       static_cast<double>(xbase[l + 96]);
            }
        }
    }
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[0] = static_cast<float>(acc);
}

double cpu_block_dot(const BlockQ6_K& blk, const float* x) {
    std::vector<float> tmp(256);
    dequant_q6_k(&blk, tmp.data(), 256);
    double s = 0.0;
    for (int i = 0; i < 256; ++i) s += static_cast<double>(tmp[i]) * x[i];
    return s;
}

}  // namespace

int main() {
    std::printf("=== Q6_K  ===\n\n");

    const int N = 8;
    std::vector<BlockQ6_K> blocks(static_cast<size_t>(N));
    std::vector<float> x(256);
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (auto& b : blocks) {
        for (int i = 0; i < 128; ++i) b.ql[i] = static_cast<uint8_t>(byte_d(rng));
        for (int i = 0; i < 64; ++i) b.qh[i] = static_cast<uint8_t>(byte_d(rng));
        for (int i = 0; i < 16; ++i) b.scales[i] = static_cast<int8_t>(byte_d(rng) - 128);
        b.d = 0x2117;
    }
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);
    for (auto& v : x) v = fd(rng);

    dsv41::cuda::BlockQ6K* d_blocks = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_blocks, sizeof(dsv41::cuda::BlockQ6K) * N);
    cudaMalloc(&d_x, 256 * sizeof(float));
    cudaMalloc(&d_out, sizeof(float) * 64);
    cudaMemcpy(d_blocks, blocks.data(), sizeof(BlockQ6_K) * N,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), 256 * sizeof(float), cudaMemcpyHostToDevice);

    int bad_a = 0, bad_b = 0;
    for (int i = 0; i < N; ++i) {
        const double ref = cpu_block_dot(blocks[static_cast<size_t>(i)], x.data());

        q6k_dot_warp_per_block_a<<<1, 32>>>(d_blocks + i, d_x, d_out);
        float got_a = 0.0f;
        cudaMemcpy(&got_a, d_out, sizeof(float), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        q6k_dot_lane_per_block<<<1, 32>>>(d_blocks + i, d_x, d_out, 1);
        float got_b = 0.0f;
        cudaMemcpy(&got_b, d_out, sizeof(float), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();

        const double ea = std::fabs(got_a - ref) / (std::fabs(ref) + 1e-9);
        const double eb = std::fabs(got_b - ref) / (std::fabs(ref) + 1e-9);
        std::printf("  %d ref=%14.6f  A=%14.6f(%.1e)  B=%14.6f(%.1e)\n", i,
                    ref, got_a, ea, got_b, eb);
        if (ea > 1e-5) ++bad_a;
        if (eb > 1e-5) ++bad_b;
    }

    std::printf("\n Awarp %d/%d \n", bad_a, N);
    std::printf(" Blane   %d/%d \n", bad_b, N);
    std::printf("\n=== %s ===\n",
                (bad_a == 0 && bad_b == 0) ? "" : "");

    cudaFree(d_blocks);
    cudaFree(d_x);
    cudaFree(d_out);
    return (bad_a == 0 && bad_b == 0) ? 0 : 1;
}
