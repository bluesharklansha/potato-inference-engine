// ===========================================================================
// diag_iq1s_gridcheck.cu -- Is the `grid` kernel argument a valid DEVICE address?
//
// Symptom: gemv_iq1s() launches fine but every execution faults with
//   cudaErrorIllegalAddress, even with fully synthetic data. All other
//   accesses in the kernel are provably in bounds, so the only remaining
//   suspect is the `grid` parameter, which gemv_iq1s() computes in HOST
//   code as `&kIQ1SGridCuda[0][0]` (a __device__ global defined in a header).
//
// This tool prints:
//   * the host-side expression value,
//   * the true device address from cudaGetSymbolAddress,
//   * cudaPointerGetAttributes on both.
// ASCII-only source on purpose: nvcc reads string literals with the system
// code page, and UTF-8 Chinese bytes can terminate a literal early.
// ===========================================================================
#include <cuda_runtime.h>

#include <cstdio>

#include "iq_grids_cuda.cuh"

namespace {

cudaError_t sym_addr(const void** out) {
    // cudaGetSymbolAddress needs the symbol; take its address in host code.
    return cudaGetSymbolAddress(const_cast<void**>(out), kIQ1SGridCuda);
}

void describe(const char* tag, const void* p) {
    cudaPointerAttributes a{};
    const cudaError_t e = cudaPointerGetAttributes(&a, const_cast<void*>(p));
    if (e != cudaSuccess) {
        std::printf("%-22s %p  -> cudaPointerGetAttributes FAILED: %s\n", tag, p,
                    cudaGetErrorString(e));
        cudaGetLastError();
        return;
    }
    std::printf("%-22s %p  -> type=%d device=%d hostPtr=%p devPtr=%p\n", tag, p,
                static_cast<int>(a.type), a.device, a.hostPointer, a.devicePointer);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("no CUDA device\n");
        return 1;
    }
    cudaSetDevice(0);
    std::printf("devices: %d\n", ndev);

    const void* host_expr = static_cast<const void*>(&kIQ1SGridCuda[0][0]);
    const void* sym = nullptr;
    const cudaError_t se = sym_addr(&sym);
    std::printf("host expr &kIQ1SGridCuda[0][0] = %p\n", host_expr);
    if (se == cudaSuccess) {
        std::printf("cudaGetSymbolAddress         = %p\n", sym);
    } else {
        std::printf("cudaGetSymbolAddress FAILED: %s\n", cudaGetErrorString(se));
        cudaGetLastError();
    }

    describe("host expr", host_expr);
    if (se == cudaSuccess) describe("symbol address", sym);

    if (se == cudaSuccess && sym != host_expr) {
        std::printf(
            "\n>>> MISMATCH: the address passed to the kernel is NOT the device\n"
            "    address of kIQ1SGridCuda. Any kernel dereferencing it faults.\n");
    } else if (se == cudaSuccess) {
        std::printf("\n>>> same address: grid argument looks valid.\n");
    }
    (void)sym;
    return 0;
}
