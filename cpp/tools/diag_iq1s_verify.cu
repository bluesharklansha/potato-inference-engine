
//



#include <cuda_runtime.h>

#include <cstdio>
#include <random>
#include <vector>

#include "cuda/iq1s.cuh"

namespace {

using dsv41::cuda::BlockIQ1S;

__device__ __constant__ int8_t kGrid[16][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0, 0, 0}, {1, 1, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 0, 0, 0},
    {0, 1, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 0, 0, 0, 0}, {1, 0, 0, 1, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 0, 0, 0}, {1, 1, 0, 1, 0, 0, 0, 0},
    {0, 0, 1, 1, 0, 0, 0, 0}, {1, 0, 1, 1, 0, 0, 0, 0},
    {0, 1, 1, 1, 0, 0, 0, 0}, {1, 1, 1, 1, 0, 0, 0, 0},
};

__device__ __forceinline__ float my_h2f(uint16_t h) {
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

__device__ __forceinline__ float sign_of(const uint8_t* qs, int i) {
    const uint8_t byte = qs[i >> 3];
    return ((byte >> (i & 7)) & 1u) ? -1.0f : 1.0f;
}


__global__ void ref_kernel(const BlockIQ1S* W, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const BlockIQ1S& b = W[idx / 256];
    const int i = idx % 256;

    const float d = my_h2f(b.d);
    const int group = i >> 5;
    const int within = i & 31;
    const uint16_t sc = b.scales[group];
    const int grid_idx = sc & 0x0F;
    const int delta = static_cast<int8_t>(sc >> 12);
    const int8_t base = kGrid[grid_idx & 0x0F][within & 7];
    const float v = static_cast<float>(base + delta);
    out[idx] = v * sign_of(b.qs, i) * d;
}


__global__ void mine_kernel(const BlockIQ1S* W, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const BlockIQ1S& b = W[idx / 256];
    const int i = idx % 256;



    const int lane = i & 31;
    const int g = i >> 5;

    const float d = my_h2f(b.d);
    const int within = lane & 31;
    const int grid_col = within & 7;
    const int sign_byte_off = lane >> 3;
    const int sign_bit = lane & 7;

    const uint16_t sc = b.scales[g];
    const int grid_idx = sc & 0x0F;
    const int delta = static_cast<int8_t>(sc >> 12);
    const uint8_t sbyte = b.qs[g * 4 + sign_byte_off];
    const float sgn = ((sbyte >> sign_bit) & 1u) ? -1.0f : 1.0f;
    const float v = static_cast<float>(
                        static_cast<int>(kGrid[grid_idx][grid_col]) + delta) *
                    sgn * d;
    out[idx] = v;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    const int N_BLOCKS = 4;
    const int N = N_BLOCKS * 256;

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<BlockIQ1S> hw(N_BLOCKS);
    for (auto& b : hw) {
        for (int k = 0; k < 32; ++k) b.qs[k] = static_cast<uint8_t>(bd(rng));
        for (int k = 0; k < 8; ++k) {
            b.scales[k] = static_cast<uint16_t>(bd(rng) | (bd(rng) << 8));
        }
        b.d = 0x2117;
    }

    BlockIQ1S* dw = nullptr;
    float* dref = nullptr;
    float* dmine = nullptr;
    cudaMalloc(&dw, sizeof(BlockIQ1S) * N_BLOCKS);
    cudaMalloc(&dref, N * sizeof(float));
    cudaMalloc(&dmine, N * sizeof(float));
    cudaMemcpy(dw, hw.data(), sizeof(BlockIQ1S) * N_BLOCKS,
               cudaMemcpyHostToDevice);

    ref_kernel<<<(N + 255) / 256, 256>>>(dw, dref, N);
    mine_kernel<<<(N + 255) / 256, 256>>>(dw, dmine, N);
    cudaDeviceSynchronize();

    std::vector<float> hr(N), hm(N);
    cudaMemcpy(hr.data(), dref, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hm.data(), dmine, N * sizeof(float), cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int k = 0; k < N; ++k) {
        if (hr[k] != hm[k]) {
            if (bad < 8) {
                std::printf("  i=%3d (g=%d lane=%2d): ref=%.6f mine=%.6f\n", k,
                            k >> 5, k & 31, hr[k], hm[k]);
            }
            ++bad;
        }
    }
    std::printf("\n %d / %d\n", bad, N);

    cudaFree(dw);
    cudaFree(dref);
    cudaFree(dmine);
    return bad ? 1 : 0;
}
