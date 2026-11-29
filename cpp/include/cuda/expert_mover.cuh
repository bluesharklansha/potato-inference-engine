// ============================================================================
// expert_mover.cuh —— CUDA 侧的分层搬运执行
//
// 这是分层调度器（tier_scheduler.hpp）的执行端。调度器只产出 CopyTask 计划，
// 本模块负责真正把数据搬到显存。
//
// 设计要点：
//
//   1. **独立 stream**：搬运走 io_stream，计算走 compute_stream。
//      两者用 event 同步，实现「算当前 token 的同时搬下一批」。
//
//   2. **ping-pong 双缓冲**：两块显存轮换。
//      当前 token 用 buf[cur]，预取写 buf[nxt]。
//      交换时机是 compute 完成后，避免覆盖正在用的数据。
//
//   3. **pinned host 缓冲**：从 mmap 的文件内存到显存，必须经过 host 内存。
//      用 cudaHostAlloc 的 pinned 内存才能让 cudaMemcpyAsync 真正异步；
//      普通页内存会被驱动退化成同步拷贝，失去流水线意义。
//
//   4. **容量限定**：ping-pong 每块的大小由显存预算决定。
//      超出容量的任务直接拒绝，由调度器降级到低层。
//
// 已知限制：
//   本模块只处理「连续区间的字节搬运」，不做反量化。
//   反量化在 kernel 里做（见 iq1s.cu），因为把量化权重搬到显存后
//   在 GPU 上解压比在 CPU 上解压再传输更省带宽。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cuda_compat.hpp"

namespace dsv41 {
namespace cuda {

/// 一块 ping-pong 缓冲的描述
struct BufferSlot {
    void*  device_ptr = nullptr;   // 显存
    void*  host_ptr = nullptr;     // pinned host 暂存
    int64_t capacity = 0;          // 字节
    bool   in_use = false;         // 是否正被计算使用
};

/// 一次搬运请求
struct MoveRequest {
    const void* src = nullptr;     // mmap 的文件地址（不可 pin）
    int64_t     bytes = 0;
    /// 在目标缓冲里的偏移
    int64_t     dst_offset = 0;
    /// 用于日志/调试
    int32_t     layer = 0;
    int32_t     expert = 0;
};

/// 搬运统计
struct MoverStats {
    int64_t requests = 0;
    int64_t bytes_moved = 0;
    int64_t buffers_swapped = 0;
    int64_t rejected_overflow = 0;   // 超出容量被拒
    int64_t fallback_sync = 0;       // 因 pinned 失败退化为同步拷贝的次数
};

/// 双缓冲搬运器
class ExpertMover {
public:
    ExpertMover() = default;
    ~ExpertMover();

    ExpertMover(const ExpertMover&) = delete;
    ExpertMover& operator=(const ExpertMover&) = delete;

    /// 初始化。
    ///
    /// total_bytes: ping-pong 的总预算（两块各一半）
    /// device:     用哪块 GPU
    ///
    /// 会分配 2 块显存 + 2 块 pinned host 暂存。
    bool init(int64_t total_bytes, int device, std::string* error = nullptr);

    /// 释放全部资源
    void shutdown();

    [[nodiscard]] bool ready() const noexcept { return slots_[0].device_ptr != nullptr; }

    /// 当前缓冲（正在被计算使用的）
    [[nodiscard]] const BufferSlot& current() const noexcept { return slots_[cur_]; }
    /// 下一块缓冲（预取的目标）
    [[nodiscard]] const BufferSlot& next() const noexcept { return slots_[1 - cur_]; }

    /// 单块容量
    [[nodiscard]] int64_t slot_capacity() const noexcept { return slots_[0].capacity; }

    /// 提交一批搬运到 io_stream，不等待完成。
    ///
    /// 目标写 next()（预取缓冲）。
    /// 返回实际接受的任务数；超容量的计入 rejected_overflow。
    int32_t submit(const MoveRequest* reqs, int32_t n);

    /// 在当前缓冲上提交一批（用于本 token 必需的数据）。
    int32_t submit_current(const MoveRequest* reqs, int32_t n);

    /// 等待 io_stream 上所有搬运完成
    bool sync_io(std::string* error = nullptr);

    /// 等待 compute_stream 完成，然后交换 ping-pong。
    ///
    /// 调用时机：本 token 计算完毕后。
    bool swap_after_compute(std::string* error = nullptr);

    /// 把 pinned host 的内容拷到显存（内部用）。
    ///
    /// 之所以分两步（文件 -> pinned host -> 显存），是因为
    /// cudaMemcpyAsync 要求 host 端是 pinned 内存才能异步。
    /// mmap 的地址不可 pin，必须中转。
    bool stage_host_async(const MoveRequest* reqs, int32_t n, int slot_index);

    [[nodiscard]] const MoverStats& stats() const noexcept { return stats_; }

    [[nodiscard]] cudaStream_t io_stream() const noexcept { return io_stream_; }
    [[nodiscard]] cudaStream_t compute_stream() const noexcept { return compute_stream_; }

    /// 描述
    [[nodiscard]] std::string describe() const;

private:
    /// 提交到指定 slot
    int32_t submit_to_slot(const MoveRequest* reqs, int32_t n, int slot_index);

    BufferSlot slots_[2];
    int32_t cur_ = 0;

    cudaStream_t io_stream_ = nullptr;
    cudaStream_t compute_stream_ = nullptr;
    cudaEvent_t  ev_io_done_ = nullptr;
    cudaEvent_t  ev_compute_done_ = nullptr;

    int device_ = -1;
    MoverStats stats_;
};

}  // namespace cuda
}  // namespace dsv41
