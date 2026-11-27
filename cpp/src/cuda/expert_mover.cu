// ============================================================================
// expert_mover.cu
// ============================================================================
#include "cuda/expert_mover.cuh"

#include <cstdio>
#include <cstring>
#include <sstream>

namespace dsv41 {
namespace cuda {

namespace {

const char* err_str(cudaError_t e) { return cudaGetErrorString(e); }

}  // namespace

ExpertMover::~ExpertMover() { shutdown(); }

bool ExpertMover::init(int64_t total_bytes, int device, std::string* error) {
    if (total_bytes <= 0) {
        if (error) *error = "total_bytes must be positive";
        return false;
    }
    if (ready()) {
        if (error) *error = "already initialized";
        return false;
    }

    device_ = device;
    cudaError_t e = cudaSetDevice(device_);
    if (e != cudaSuccess) {
        if (error) *error = std::string("cudaSetDevice: ") + err_str(e);
        return false;
    }

    // 两块均分
    const int64_t per = (total_bytes / 2) & ~int64_t{4095};   // 4 KiB 对齐下取整
    if (per < (1 << 20)) {
        if (error) *error = "per-slot capacity below 1 MiB";
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        BufferSlot& s = slots_[i];
        s.capacity = per;

        e = cudaMalloc(&s.device_ptr, static_cast<size_t>(per));
        if (e != cudaSuccess) {
            if (error) {
                *error = std::string("cudaMalloc __: ") + err_str(e);
            }
            shutdown();
            return false;
        }

        // pinned host 暂存：cudaMemcpyAsync 必须用它才能真异步
        e = cudaHostAlloc(&s.host_ptr, static_cast<size_t>(per),
                          cudaHostAllocDefault);
        if (e != cudaSuccess) {
            if (error) {
                *error = std::string("cudaHostAlloc __: ") + err_str(e);
            }
            shutdown();
            return false;
        }
        std::memset(s.host_ptr, 0, static_cast<size_t>(per));
        s.in_use = false;
    }

    e = cudaStreamCreateWithFlags(&io_stream_, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        if (error) *error = std::string("__ io_stream __: ") + err_str(e);
        shutdown();
        return false;
    }
    e = cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        if (error) {
            *error = std::string("__ compute_stream __: ") + err_str(e);
        }
        shutdown();
        return false;
    }

    e = cudaEventCreateWithFlags(&ev_io_done_, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        if (error) *error = std::string("__ ev_io_done __: ") + err_str(e);
        shutdown();
        return false;
    }
    e = cudaEventCreateWithFlags(&ev_compute_done_, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        if (error) {
            *error = std::string("__ ev_compute_done __: ") + err_str(e);
        }
        shutdown();
        return false;
    }

    cur_ = 0;
    stats_ = MoverStats{};
    return true;
}

void ExpertMover::shutdown() {
    cudaError_t prev = cudaGetLastError();

    if (ev_compute_done_) { cudaEventDestroy(ev_compute_done_); ev_compute_done_ = nullptr; }
    if (ev_io_done_) { cudaEventDestroy(ev_io_done_); ev_io_done_ = nullptr; }
    if (compute_stream_) { cudaStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (io_stream_) { cudaStreamDestroy(io_stream_); io_stream_ = nullptr; }

    for (int i = 0; i < 2; ++i) {
        if (slots_[i].host_ptr) {
            cudaFreeHost(slots_[i].host_ptr);
            slots_[i].host_ptr = nullptr;
        }
        if (slots_[i].device_ptr) {
            cudaFree(slots_[i].device_ptr);
            slots_[i].device_ptr = nullptr;
        }
        slots_[i].capacity = 0;
        slots_[i].in_use = false;
    }
    cur_ = 0;
    (void)prev;
}

bool ExpertMover::stage_host_async(const MoveRequest* reqs, int32_t n,
                                   int slot_index) {
    if (!reqs || n <= 0) return true;
    if (slot_index < 0 || slot_index > 1) return false;
    BufferSlot& s = slots_[slot_index];

    // 第一步：文件内存 -> pinned host（CPU 侧 memcpy，同步）
    // 这一步无法异步，因为源是 mmap 的普通内存。
    // 但它是纯粹的本地内存拷贝，比走 PCIe 快得多。
    for (int32_t i = 0; i < n; ++i) {
        const MoveRequest& r = reqs[i];
        if (r.bytes <= 0 || !r.src) continue;
        if (r.dst_offset + r.bytes > s.capacity) {
            ++stats_.rejected_overflow;
            continue;
        }
        std::memcpy(static_cast<uint8_t*>(s.host_ptr) + r.dst_offset,
                    r.src, static_cast<size_t>(r.bytes));
    }

    // 第二步：pinned host -> 显存（异步）
    cudaError_t e = cudaMemcpyAsync(s.device_ptr, s.host_ptr,
                                    static_cast<size_t>(s.capacity),
                                    cudaMemcpyHostToDevice, io_stream_);
    if (e != cudaSuccess) {
        // 退化为同步拷贝，保证正确性
        e = cudaMemcpy(s.device_ptr, s.host_ptr,
                       static_cast<size_t>(s.capacity),
                       cudaMemcpyHostToDevice);
        ++stats_.fallback_sync;
        if (e != cudaSuccess) return false;
    }
    return true;
}

int32_t ExpertMover::submit(const MoveRequest* reqs, int32_t n) {
    return submit_to_slot(reqs, n, 1 - cur_);
}

int32_t ExpertMover::submit_current(const MoveRequest* reqs, int32_t n) {
    return submit_to_slot(reqs, n, cur_);
}

int32_t ExpertMover::submit_to_slot(const MoveRequest* reqs, int32_t n,
                                    int slot_index) {
    if (!ready() || !reqs || n <= 0) return 0;
    BufferSlot& s = slots_[slot_index];

    // 先检查容量
    int64_t need = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int64_t end = reqs[i].dst_offset + reqs[i].bytes;
        if (end > need) need = end;
    }
    if (need > s.capacity) {
        stats_.rejected_overflow += n;
        return 0;
    }

    if (!stage_host_async(reqs, n, slot_index)) return 0;

    int64_t moved = 0;
    for (int32_t i = 0; i < n; ++i) moved += reqs[i].bytes;
    stats_.bytes_moved += moved;
    stats_.requests += n;
    return n;
}

bool ExpertMover::sync_io(std::string* error) {
    if (!ready()) {
        if (error) *error = "not initialized";
        return false;
    }
    cudaError_t e = cudaEventRecord(ev_io_done_, io_stream_);
    if (e != cudaSuccess) {
        if (error) *error = std::string("record io event: ") + err_str(e);
        return false;
    }
    e = cudaEventSynchronize(ev_io_done_);
    if (e != cudaSuccess) {
        if (error) *error = std::string("wait io event: ") + err_str(e);
        return false;
    }
    return true;
}

bool ExpertMover::swap_after_compute(std::string* error) {
    if (!ready()) {
        if (error) *error = "not initialized";
        return false;
    }

    // 1. 等计算完成（保证当前缓冲不再被读）
    cudaError_t e = cudaEventRecord(ev_compute_done_, compute_stream_);
    if (e != cudaSuccess) {
        if (error) *error = std::string("record compute event: ") + err_str(e);
        return false;
    }
    e = cudaEventSynchronize(ev_compute_done_);
    if (e != cudaSuccess) {
        if (error) *error = std::string("wait compute: ") + err_str(e);
        return false;
    }

    // 2. 等预取完成（保证下一块数据可用）
    if (!sync_io(error)) return false;

    // 3. 交换
    cur_ = 1 - cur_;
    ++stats_.buffers_swapped;
    return true;
}

std::string ExpertMover::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    if (!ready()) {
        os << "ExpertMover not initialized\n";
        return os.str();
    }
    const double mb = static_cast<double>(slots_[0].capacity) / (1024.0 * 1024.0);
    os << "ExpertMover: per-slot " << mb << " MiB  x2 = " << (mb * 2) << " MiB\n";
    os << "  cur=" << cur_ << "  moves " << stats_.requests << " ops  "
       << static_cast<double>(stats_.bytes_moved) / (1024.0 * 1024.0)
       << " MiB  swaps " << stats_.buffers_swapped << " ops";
    if (stats_.rejected_overflow) {
        os << "  overflow rejected " << stats_.rejected_overflow << " _\n";
    }
    if (stats_.fallback_sync) {
        os << "  fallback sync " << stats_.fallback_sync << " _\n";
    }
    return os.str();
}

}  // namespace cuda
}  // namespace dsv41
