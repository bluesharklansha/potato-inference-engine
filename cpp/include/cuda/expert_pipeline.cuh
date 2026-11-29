// ============================================================================
// expert_pipeline.cuh -- H2D/GEMV interleaved pipeline for one expert
//
// Why this module exists:
//   ExpertStream::forward_gpu used one shared d_w_ buffer for gate/up/down,
//   so every step was fully serial: copy, compute, copy, compute, copy,
//   compute. Measured cost for one IQ1_S expert:
//     H2D  2.4 MB at PCIe ~2 GB/s  -> 1.2 ms  (x3 = 3.6 ms)
//     GEMV 5120x2304               -> 0.6 ms  (x3 = 1.8 ms)
//   Serial total ~5.4 ms, of which 3.6 ms is spent waiting on PCIe while the
//   GPU sits idle.
//
//   gate and up share the same input x and are independent of each other,
//   so their copies and GEMV can overlap. down depends on swiglu(gate,up)
//   for its *input*, but its *weights* can be copied while gate/up are
//   still computing.
//
//   Timeline with two streams and three separate weight buffers:
//     io      : [H2D gate][H2D up    ][H2D down        ]
//     compute :          [GEMV gate  ][GEMV up         ][GEMV down]
//     ms      : 0    1.2     2.4  3.0     3.6   4.2     5.0
//
//   Idealised 3.0 ms instead of 5.4 ms. Realistic: 3.5-4.0 ms.
//
// Hard requirements:
//   1. three *separate* device buffers (a shared one makes overlap impossible)
//   2. copies go through a pinned host staging buffer, otherwise
//      cudaMemcpyAsync silently degrades to a synchronous copy and the
//      pipeline gains nothing
//   3. cudaEvent synchronises compute against the matching copy
// ============================================================================
#pragma once

#include <cstdint>
#include <string>

#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

/// Descriptor of one row-slice to copy. Bytes are exact, not derived.
struct PipeTensor {
    const void* src = nullptr;   // mmap address of this expert's slice
    int64_t     bytes = 0;       // exact byte count of the slice
    int32_t     rows = 0;        // output rows
    int32_t     cols = 0;        // input elements per row
    int32_t     type = -1;       // 19 = IQ1_S, 16 = IQ2_XXS
};

struct PipeStats {
    int64_t calls = 0;
    double  total_ms = 0.0;
    double  io_ms = 0.0;
    double  compute_ms = 0.0;
};

/// Three-stage pipeline for a single expert forward pass.
class ExpertPipeline {
public:
    ExpertPipeline() = default;
    ~ExpertPipeline();

    ExpertPipeline(const ExpertPipeline&) = delete;
    ExpertPipeline& operator=(const ExpertPipeline&) = delete;

    /// Allocate buffers. Sizes are the per-expert byte counts of gate/up/down.
    bool init(int32_t device, int32_t dim, int32_t inter, int64_t gate_bytes,
              int64_t up_bytes, int64_t down_bytes, std::string* error = nullptr);

    void shutdown();
    [[nodiscard]] bool ready() const noexcept {
        return buf_.io != nullptr && buf_.d_w_gate != nullptr;
    }

    /// out = down( swiglu( gate(x), up(x) ) ), with copies overlapped.
    bool forward(const PipeTensor& gate, const PipeTensor& up,
                 const PipeTensor& down, const float* x, float* out,
                 int32_t dim, int32_t inter, float limit,
                 std::string* error = nullptr);

    [[nodiscard]] const PipeStats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::string describe() const;

private:
    bool ensure_capacity(int64_t gb, int64_t ub, int64_t db, std::string* error);

    struct Buffers {
        void* d_w_gate = nullptr;
        void* d_w_up = nullptr;
        void* d_w_down = nullptr;

        void* h_w_gate = nullptr;   // pinned staging
        void* h_w_up = nullptr;
        void* h_w_down = nullptr;

        void* d_x = nullptr;
        void* d_y_gate = nullptr;
        void* d_y_up = nullptr;
        void* d_act = nullptr;
        void* d_out = nullptr;

        int64_t cap_w_gate = 0;
        int64_t cap_w_up = 0;
        int64_t cap_w_down = 0;
        int32_t cap_io = 0;
        int32_t cap_dim = 0;

        cudaStream_t io = nullptr;
        cudaStream_t compute = nullptr;

        cudaEvent_t ev_gate_ready = nullptr;
        cudaEvent_t ev_up_ready = nullptr;
        cudaEvent_t ev_down_ready = nullptr;
        cudaEvent_t ev_gate_done = nullptr;
        cudaEvent_t ev_up_done = nullptr;
    } buf_;

    int32_t device_ = -1;
    int32_t dim_ = 0;
    int32_t inter_ = 0;
    PipeStats stats_;
};

}  // namespace cuda
}  // namespace dsv41
