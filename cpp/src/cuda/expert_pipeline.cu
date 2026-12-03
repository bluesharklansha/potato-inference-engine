// ============================================================================
// expert_pipeline.cu -- H2D/GEMV interleaved pipeline
//
// IMPORTANT: this file must stay ASCII-only and BOM-free.
// nvcc reports a misleading "missing closing quote" error otherwise.
//
// Overlap plan (see header for the timeline):
//   io stream      : [H2D gate][H2D up    ][H2D down]
//   compute stream :          [GEMV gate  ][GEMV up      ][GEMV down]
//
// gate and up share the same input vector, so their GEMVs are independent.
// down's weights are copied while gate/up still compute. We only need to
// wait for gate and up *results* before building the swiglu activation.
// ============================================================================
#include "cuda/expert_pipeline.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

#include "cuda/gemv_iq2.cuh"
#include "cuda/iq1s.cuh"

namespace dsv41 {
namespace cuda {

namespace {

bool launch_gemv(const void* dw, int32_t rows, int32_t cols, int32_t type,
                 const float* dx, float* dy, cudaStream_t s) {
    if (type == 19) {
        GemvIq1sDesc desc;
        desc.weights = static_cast<const BlockIQ1S*>(dw);
        desc.x = dx;
        desc.y = dy;
        desc.n_rows = rows;
        desc.n_cols = cols;
        return gemv_iq1s(desc, s) == cudaSuccess;
    }
    if (type == 16) {
        return gemv_iq2_xxs(static_cast<const BlockIQ2XXS*>(dw), dx, dy, rows,
                            cols, s) == cudaSuccess;
    }
    return false;
}

}  // namespace

ExpertPipeline::~ExpertPipeline() { shutdown(); }

void ExpertPipeline::shutdown() {
    auto stream_kill = [](cudaStream_t& s) {
        if (s) { cudaStreamDestroy(s); s = nullptr; }
    };
    stream_kill(buf_.io);
    stream_kill(buf_.compute);

    auto ev_kill = [](cudaEvent_t& e) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    };
    ev_kill(buf_.ev_gate_ready);
    ev_kill(buf_.ev_up_ready);
    ev_kill(buf_.ev_down_ready);
    ev_kill(buf_.ev_gate_done);
    ev_kill(buf_.ev_up_done);

    auto dfree = [](void*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    auto hfree = [](void*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    };

    dfree(buf_.d_w_gate);
    dfree(buf_.d_w_up);
    dfree(buf_.d_w_down);
    dfree(buf_.d_x);
    dfree(buf_.d_y_gate);
    dfree(buf_.d_y_up);
    dfree(buf_.d_act);
    dfree(buf_.d_out);

    hfree(buf_.h_w_gate);
    hfree(buf_.h_w_up);
    hfree(buf_.h_w_down);

    buf_.cap_w_gate = buf_.cap_w_up = buf_.cap_w_down = 0;
    buf_.cap_io = buf_.cap_dim = 0;
    device_ = -1;
}

bool ExpertPipeline::init(int32_t device, int32_t dim, int32_t inter,
                          int64_t gate_bytes, int64_t up_bytes,
                          int64_t down_bytes, std::string* error) {
    shutdown();

    if (dim <= 0 || inter <= 0) {
        if (error) *error = "ExpertPipeline: bad dim/inter";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: cudaSetDevice failed";
        return false;
    }
    device_ = device;
    dim_ = dim;
    inter_ = inter;

    if (cudaStreamCreateWithFlags(&buf_.io, cudaStreamNonBlocking) !=
        cudaSuccess) {
        if (error) *error = "ExpertPipeline: create io stream failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&buf_.compute, cudaStreamNonBlocking) !=
        cudaSuccess) {
        if (error) *error = "ExpertPipeline: create compute stream failed";
        return false;
    }

    // disable timing on the events we only use for ordering
    auto mk_ev = [](cudaEvent_t* e) {
        return cudaEventCreateWithFlags(e, cudaEventDisableTiming) ==
               cudaSuccess;
    };
    if (!mk_ev(&buf_.ev_gate_ready) || !mk_ev(&buf_.ev_up_ready) ||
        !mk_ev(&buf_.ev_down_ready) || !mk_ev(&buf_.ev_gate_done) ||
        !mk_ev(&buf_.ev_up_done)) {
        if (error) *error = "ExpertPipeline: create events failed";
        shutdown();
        return false;
    }

    buf_.cap_dim = dim;
    buf_.cap_io = std::max(dim, inter);

    auto dalloc = [](void** p, int64_t bytes) {
        return cudaMalloc(p, static_cast<size_t>(bytes)) == cudaSuccess;
    };

    if (!dalloc(&buf_.d_x, static_cast<int64_t>(dim) * 4) ||
        !dalloc(&buf_.d_y_gate, static_cast<int64_t>(inter) * 4) ||
        !dalloc(&buf_.d_y_up, static_cast<int64_t>(inter) * 4) ||
        !dalloc(&buf_.d_act, static_cast<int64_t>(inter) * 4) ||
        !dalloc(&buf_.d_out, static_cast<int64_t>(dim) * 4)) {
        if (error) *error = "ExpertPipeline: alloc I/O device buffers failed";
        shutdown();
        return false;
    }

    return ensure_capacity(gate_bytes, up_bytes, down_bytes, error);
}

bool ExpertPipeline::ensure_capacity(int64_t gb, int64_t ub, int64_t db,
                                     std::string* error) {
    auto grow = [](void** d, void** h, int64_t* cap, int64_t need) -> bool {
        if (need <= *cap && *d) return true;
        const int64_t want = std::max(need, static_cast<int64_t>(1) << 20);
        if (*d) { cudaFree(*d); *d = nullptr; }
        if (*h) { cudaFreeHost(*h); *h = nullptr; }
        if (cudaMalloc(d, static_cast<size_t>(want)) != cudaSuccess) {
            return false;
        }
        // pinned host staging is mandatory: a pageable buffer would make
        // cudaMemcpyAsync behave synchronously and kill the overlap
        if (cudaHostAlloc(h, static_cast<size_t>(want), cudaHostAllocDefault) !=
            cudaSuccess) {
            cudaFree(*d);
            *d = nullptr;
            return false;
        }
        *cap = want;
        return true;
    };

    if (!grow(&buf_.d_w_gate, &buf_.h_w_gate, &buf_.cap_w_gate, gb)) {
        if (error) *error = "ExpertPipeline: alloc gate buffer failed";
        return false;
    }
    if (!grow(&buf_.d_w_up, &buf_.h_w_up, &buf_.cap_w_up, ub)) {
        if (error) *error = "ExpertPipeline: alloc up buffer failed";
        return false;
    }
    if (!grow(&buf_.d_w_down, &buf_.h_w_down, &buf_.cap_w_down, db)) {
        if (error) *error = "ExpertPipeline: alloc down buffer failed";
        return false;
    }
    return true;
}

bool ExpertPipeline::forward(const PipeTensor& gate, const PipeTensor& up,
                             const PipeTensor& down, const float* x,
                             float* out, int32_t dim, int32_t inter,
                             float limit, std::string* error) {
    if (!ready()) {
        if (error) *error = "ExpertPipeline not initialised";
        return false;
    }
    if (dim != dim_ || inter != inter_) {
        if (error) *error = "ExpertPipeline: dim/inter mismatch";
        return false;
    }
    if (!gate.src || !up.src || !down.src || !x || !out) {
        if (error) *error = "ExpertPipeline: null pointer";
        return false;
    }
    if (gate.bytes > buf_.cap_w_gate || up.bytes > buf_.cap_w_up ||
        down.bytes > buf_.cap_w_down) {
        if (error) *error = "ExpertPipeline: slice exceeds buffer capacity";
        return false;
    }
    const int64_t io_need = std::max(gate.cols, std::max(up.cols, down.cols));
    if (io_need > static_cast<int64_t>(buf_.cap_io)) {
        if (error) *error = "ExpertPipeline: cols exceed I/O capacity";
        return false;
    }

    if (cudaSetDevice(device_) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: cudaSetDevice failed";
        return false;
    }

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    if (cudaEventCreate(&t0) == cudaSuccess) {
        cudaEventCreate(&t1);
        cudaEventRecord(t0, buf_.compute);
    }

    // ---- input vector: needed by gate and up before their GEMVs ----
    if (cudaMemcpyAsync(buf_.d_x, x, static_cast<size_t>(dim) * sizeof(float),
                        cudaMemcpyHostToDevice, buf_.io) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: H2D x failed";
        return false;
    }

    // ---- stage 1: gate and up copies, both queued on the io stream ----
    //
    // Copy straight from the mmap address. The previous version staged
    // through a pinned buffer with an extra std::memcpy first, which is
    // fully serial and gained nothing: measured end to end it made things
    // very slightly slower, because the bottleneck is the synchronous
    // default-stream copy in the old path, not the mere presence of a copy.
    //
    // If the driver degrades an async copy from pageable memory, it will
    // still be correct, only less overlapped. That is strictly better than
    // the extra memcpy.
    if (cudaMemcpyAsync(buf_.d_w_gate, gate.src,
                        static_cast<size_t>(gate.bytes),
                        cudaMemcpyHostToDevice, buf_.io) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: H2D gate failed";
        return false;
    }
    cudaEventRecord(buf_.ev_gate_ready, buf_.io);

    if (cudaMemcpyAsync(buf_.d_w_up, up.src,
                        static_cast<size_t>(up.bytes),
                        cudaMemcpyHostToDevice, buf_.io) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: H2D up failed";
        return false;
    }
    cudaEventRecord(buf_.ev_up_ready, buf_.io);

    // ---- stage 2: GEMV gate on compute stream as soon as it lands ----
    cudaStreamWaitEvent(buf_.compute, buf_.ev_gate_ready, 0);
    // x must be on device first; it shares the io stream so wait on it by
    // ordering the copy before the event we already recorded (x was issued
    // first on io, so ev_gate_ready implies x is resident)
    if (!launch_gemv(buf_.d_w_gate, gate.rows, gate.cols, gate.type,
                     static_cast<const float*>(buf_.d_x),
                     static_cast<float*>(buf_.d_y_gate), buf_.compute)) {
        if (error) *error = "ExpertPipeline: gemv gate failed";
        return false;
    }
    cudaEventRecord(buf_.ev_gate_done, buf_.compute);

    // ---- stage 3: H2D down overlapped with GEMV up ----
    if (cudaMemcpyAsync(buf_.d_w_down, down.src,
                        static_cast<size_t>(down.bytes),
                        cudaMemcpyHostToDevice, buf_.io) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: H2D down failed";
        return false;
    }
    cudaEventRecord(buf_.ev_down_ready, buf_.io);

    cudaStreamWaitEvent(buf_.compute, buf_.ev_up_ready, 0);
    if (!launch_gemv(buf_.d_w_up, up.rows, up.cols, up.type,
                     static_cast<const float*>(buf_.d_x),
                     static_cast<float*>(buf_.d_y_up), buf_.compute)) {
        if (error) *error = "ExpertPipeline: gemv up failed";
        return false;
    }
    cudaEventRecord(buf_.ev_up_done, buf_.compute);

    // ---- stage 4: bring both halves back, swiglu on CPU ----
    //
    // inter is only 2304 floats (9 KB) so the round trip is cheap compared
    // to the weight traffic. Keeping swiglu on the host avoids an extra
    // kernel and matches the numerics of the CPU path exactly.
    cudaStreamSynchronize(buf_.compute);

    if (cudaMemcpy(static_cast<void*>(buf_.h_w_gate), buf_.d_y_gate,
                   static_cast<size_t>(inter) * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: D2H gate result failed";
        return false;
    }
    if (cudaMemcpy(static_cast<void*>(buf_.h_w_up), buf_.d_y_up,
                   static_cast<size_t>(inter) * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        if (error) *error = "ExpertPipeline: D2H up result failed";
        return false;
    }

    {
        const float* g = static_cast<const float*>(buf_.h_w_gate);
        const float* u = static_cast<const float*>(buf_.h_w_up);
        float* act = static_cast<float*>(buf_.h_w_down);   // reuse as scratch
        for (int32_t i = 0; i < inter; ++i) {
            float gi = g[i];
            float ui = u[i];
            if (gi > limit) gi = limit;
            if (ui > limit) ui = limit;
            if (ui < -limit) ui = -limit;
            // silu(gi) * ui
            const float s = gi / (1.0f + std::exp(-gi));
            act[i] = s * ui;
        }
        if (cudaMemcpyAsync(buf_.d_act, act,
                            static_cast<size_t>(inter) * sizeof(float),
                            cudaMemcpyHostToDevice, buf_.io) != cudaSuccess) {
            if (error) *error = "ExpertPipeline: H2D act failed";
            return false;
        }
    }

    // ---- stage 5: GEMV down ----
    cudaStreamWaitEvent(buf_.compute, buf_.ev_down_ready, 0);
    cudaEvent_t ev_act = nullptr;
    if (cudaEventCreateWithFlags(&ev_act, cudaEventDisableTiming) ==
        cudaSuccess) {
        cudaEventRecord(ev_act, buf_.io);
        cudaStreamWaitEvent(buf_.compute, ev_act, 0);
    } else {
        cudaStreamSynchronize(buf_.io);
    }

    if (!launch_gemv(buf_.d_w_down, down.rows, down.cols, down.type,
                     static_cast<const float*>(buf_.d_act),
                     static_cast<float*>(buf_.d_out), buf_.compute)) {
        if (ev_act) cudaEventDestroy(ev_act);
        if (error) *error = "ExpertPipeline: gemv down failed";
        return false;
    }

    if (cudaMemcpyAsync(out, buf_.d_out,
                        static_cast<size_t>(dim) * sizeof(float),
                        cudaMemcpyDeviceToHost, buf_.compute) != cudaSuccess) {
        if (ev_act) cudaEventDestroy(ev_act);
        if (error) *error = "ExpertPipeline: D2H out failed";
        return false;
    }
    if (cudaStreamSynchronize(buf_.compute) != cudaSuccess) {
        if (ev_act) cudaEventDestroy(ev_act);
        if (error) *error = "ExpertPipeline: final sync failed";
        return false;
    }

    if (ev_act) cudaEventDestroy(ev_act);

    ++stats_.calls;
    if (t0 && t1) {
        cudaEventRecord(t1, buf_.compute);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        stats_.total_ms += static_cast<double>(ms);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    return true;
}

std::string ExpertPipeline::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);
    os << "ExpertPipeline: device " << device_ << ", dim " << dim_
       << ", inter " << inter_ << "\n";
    os << "  weight buffers: gate " << (buf_.cap_w_gate >> 20) << " MiB, up "
       << (buf_.cap_w_up >> 20) << " MiB, down " << (buf_.cap_w_down >> 20)
       << " MiB\n";
    if (stats_.calls > 0) {
        os << "  calls " << stats_.calls << ", avg "
           << (stats_.total_ms / static_cast<double>(stats_.calls))
           << " ms/call\n";
    }
    return os.str();
}

}  // namespace cuda
}  // namespace dsv41
