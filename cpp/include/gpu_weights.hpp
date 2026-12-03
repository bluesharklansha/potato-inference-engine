// ============================================================================
// gpu_weights.hpp —— GPU 权重常驻管理
//
// 为什么需要常驻：
//   实测单 token 要读 7.78 GB 量化权重，PCIe 只有 2.0 GiB/s。
//   每次 matvec 都上传/下发的话，传输开销远超计算（收益 <1x）。
//   所以必须**一次性上传、之后只读显存**。
//
// 显存预算：
//   两卡各 7.8 GiB，共约 15.6 GiB；权重总量 7.78 GB。
//   理论上全部常驻可行，但要扣掉 KV cache、激活、workspace。
//   实际按设备预算分配，超出的部分留在 CPU（自动回退）。
//
// 分片策略（对齐原始需求）：
//   - **按张量整体分配到大显存的卡**，不把一个张量拆分到多卡
//     （对应「不要把专家拆到多个 NUMA/多张卡」的思想）
//   - 优先填满前面的卡，再填后面的
//   - 每卡可设保留量（reserved_bytes），默认 0
//
// 构建开关：
//   未定义 DSV41_WITH_CUDA 时，本类退化为空实现——
//   所有 ensure() 返回 nullptr，调用方自动走 CPU 路径。
//   这样不带 CUDA 的环境也能编译和测试。
// ============================================================================
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_loader.hpp"
#include "linear.hpp"

namespace dsv41 {

/// 张量在显存中的副本
struct GpuTensor {
    void* device_ptr = nullptr;    // 显存起始
    int64_t bytes = 0;             // 占用字节
    int32_t device = -1;           // 在哪块卡
    int32_t type_id = 0;
    int64_t n_in = 0;
    int64_t n_out = 0;
    bool pinned = false;           // 是否常驻（不参与淘汰）
};

/// 单卡统计
struct GpuDeviceStats {
    int32_t device = -1;
    int64_t total_bytes = 0;
    int64_t used_bytes = 0;
    int64_t reserved_bytes = 0;
    int32_t n_tensors = 0;

    [[nodiscard]] int64_t free_bytes() const noexcept {
        return total_bytes - reserved_bytes - used_bytes;
    }
};

/// GPU 权重管理器
///
/// 不持有 cudaStream 等需要 CUDA 头文件的成员，
/// 只用 void* 表达显存指针，实际调用在 .cpp 里按宏分支。
class GpuWeightStore {
public:
    GpuWeightStore() = default;
    ~GpuWeightStore();

    GpuWeightStore(const GpuWeightStore&) = delete;
    GpuWeightStore& operator=(const GpuWeightStore&) = delete;

    /// 初始化。devices 为空表示不使用 GPU。
    bool init(const std::vector<int32_t>& devices,
              int64_t reserved_per_gpu = 0, std::string* error = nullptr);

    void shutdown();

    [[nodiscard]] bool ready() const noexcept { return !devices_.empty(); }

    /// 确保某个张量在显存里；失败返回 nullptr（调用方回退 CPU）
    /// 按角色设置设备，之后 ensure 会自动据此选卡。
    ///
    /// resident_device: 常驻权重（路由层/共享专家/注意力/embedding）
    /// stream_device:   流式专家（张量名含 "_exps"）
    ///
    /// 用户要求：常驻放低带宽卡（不消耗搬运带宽），
    ///          流式专家放高带宽卡（每 token 都要 H2D）。
    /// 传 -1 表示该角色不做限制（自动选）。
    void set_role_devices(int32_t resident_device, int32_t stream_device) {
        resident_device_ = resident_device;
        stream_device_ = stream_device;
    }


    /// 指定注意力权重专用的设备（-1 = 不指定，走角色分卡）。
    ///
    /// 用户要求：注意力单独跑一张卡，不跟专家流式抢显存和带宽。
    /// 设置后 load_attn_weights 会把所有注意力张量挂到该设备。
    void set_attention_device(int32_t dev) noexcept {
        attention_device_ = dev;
    }
    [[nodiscard]] int32_t attention_device() const noexcept {
        return attention_device_;
    }
    [[nodiscard]] int32_t resident_device() const noexcept {
        return resident_device_;
    }
    [[nodiscard]] int32_t stream_device() const noexcept {
        return stream_device_;
    }

    /// prefer_device: 指定放到哪块卡（-1 = 自动选剩余最多的）。
    ///
    /// 按角色分卡（用户要求）：
    ///   低带宽卡 -> gate_inp / shexp / 注意力等常驻权重
    ///   高带宽卡 -> 路由专家（_exps，需要频繁 H2D）
    ///
    /// 指定的卡装不下时**不会**自动溢出到别的卡 —— 静默换卡会让
    /// 「按带宽分工」失效且不容易发现。调用方应先用 stats() 检查容量。
    const GpuTensor* ensure(const GgufLoader& loader, const std::string& name,
                            std::string* error = nullptr,
                            int32_t prefer_device = -1);

    /// 为一组「子矩阵」建立 GPU 视图。
    ///
    /// 用于块对角权重（如 attn_output_a 的 8 组）：整张量上传一次，
    /// 然后为每组在显存里切一个区间。
    ///
    /// name:        整张量名
    /// n_slices:    切几份
    /// slice_rows:  每份多少行
    ///
    /// 成功返回 true，out 数组填 n_slices 个视图（指向同一次分配）。
    bool ensure_slice_views(const GgufLoader& loader, const std::string& name,
                            int32_t n_slices, int64_t slice_rows,
                            std::vector<GpuTensor>* out,
                            std::string* error = nullptr,
                              int32_t prefer_device = -1);

    /// 建立并**持有**一组子视图，返回指向内部存储的指针数组。
    ///
    /// 与 ensure_slice_views 的区别：视图存在 store 内部（key 为 name），
    /// 生命周期与 store 一致。调用方只拿裸指针，不拥有内存。
    /// 这样即使调用方的结构体被拷贝，指针也仍然有效。
    ///
    /// 同一 name 重复调用返回同一组指针（幂等）。
    bool hold_slice_views(const GgufLoader& loader, const std::string& name,
                          int32_t n_slices, int64_t slice_rows,
                          const GpuTensor** out, std::string* error = nullptr,
                        int32_t prefer_device = -1);

    [[nodiscard]] bool has(const std::string& name) const;
    [[nodiscard]] const GpuTensor* find(const std::string& name) const;

    [[nodiscard]] const std::vector<GpuDeviceStats>& stats() const noexcept {
        return stats_;
    }
    [[nodiscard]] int64_t used_bytes() const noexcept;

    [[nodiscard]] std::string describe() const;

    void clear();

    /// 上传的次数与字节（诊断用）
    [[nodiscard]] int64_t upload_count() const noexcept { return uploads_; }
    [[nodiscard]] int64_t upload_bytes() const noexcept { return uploaded_; }

private:
    int32_t pick_device(int64_t bytes) const;

    std::vector<int32_t> devices_;
    std::vector<GpuDeviceStats> stats_;
    std::unordered_map<std::string, GpuTensor> tensors_;

    /// 子视图池。
    /// 用一个 vector 持有实际 GpuTensor，保证指针稳定（不再 reallocate 后失效：
    /// 每个 name 一个独立 vector，push 只发生在首次建立时）。
    std::unordered_map<std::string, std::vector<GpuTensor>> slice_pool_;
    int32_t resident_device_ = -1;   // 常驻权重目标卡
    int32_t stream_device_ = -1;
    /// 注意力专用设备（-1 = 不指定）
    int32_t attention_device_ = -1;     // 流式专家目标卡
    int64_t reserved_per_gpu_ = 0;
    int64_t uploads_ = 0;
    int64_t uploaded_ = 0;
};

/// gpu_matvec / gpu_swiglu_ffn 使用的 CUDA 流。
///
/// 其他 GPU 路径（例如 ExpertStream）也应该用这一条流，
/// 否则会引入跨流隐式同步，实测让共享专家慢 8 倍。
cudaStream_t matvec_stream();

/// 实测某张卡的 H2D 带宽（字节/秒）。失败返回 0。
///
/// 为什么不用标称值：本机链路会因接触不良降级，
/// nvidia-smi 报的 gen/width 反应不了实际吞吐
/// （实测报 Gen1 但跑出 5.5 GB/s，是 Gen2 的速度）。
int64_t probe_h2d_bandwidth(int32_t device, int64_t bytes = 8LL << 20);

/// 某个量化类型是否支持 GPU GEMV
bool gpu_gemv_supported(int32_t type_id);

/// 在 GPU 上做一次 GEMV：y = W * x（x 上传、y 下载都是小量）
/// 预分配 GEMV 用的 scratch 缓冲（x/y/z/w 各一块）。
///
/// 为什么必须显式预分配：scratch_get 是**惰性**分配（第一次用到才 cudaMalloc），
/// 而常驻专家池是按「当前剩余显存」建池的、会把显存吃满。
/// 结果就是第一次 attention GEMV 申请 256 KB 也 OOM，
/// 静默回退 CPU —— 实测 attn_q/attn_kv/attn_qr/attn_wo 合计 ~296 ms/token
/// 全部落到 CPU 上跑（是 GPU 的十几倍慢）。
///
/// 所以在建池**之前**调用本函数，把缓冲先占下来。
bool gpu_scratch_reserve(int32_t device, int32_t max_floats);

bool gpu_matvec(const GpuTensor& t, const float* x, float* y,
                std::string* error = nullptr);

/// 批量 GEMV：n 个权重各自算 y[i] = W[i] * x[i]，共用一次同步。
///
/// 为什么需要：
///   attention 的 wo_a 有 o_groups(=8) 个独立矩阵。
///   逐组调 gpu_matvec 会做 8 轮「H2D + GEMV + D2H + 同步」，
///   全部串行。实测 wo 耗时是 wq_b 的 5.4 倍，而计算量相近，
///   差距几乎全在这 8 次往返上。
///
///   本函数把 n 组全部提交到同一条流，只在最后同步一次。
///
/// weights / xs / ys 三个数组长度都是 n，一一对应。
bool gpu_matvec_group(const GpuTensor* const* weights, int32_t n,
                      const float* const* xs, float* const* ys,
                      std::string* error = nullptr);

/// 一次完整的 SwiGLU FFN，三段 GEMV 共用一次同步。
///
/// 为什么单独提供：
///   逐段调用 gpu_matvec 会做 3 轮「H2D + GEMV + D2H + cudaStreamSynchronize」。
///   共享专家每层都要走这条路，40 层下来同步开销可观。
///   本函数把三段串在一条流上，只在最后同步一次：
///     H2D x -> GEMV gate -> GEMV up -> D2H 两者 -> CPU swiglu
///           -> H2D act -> GEMV down -> D2H out -> 一次 sync
///
/// 三块权重必须都已常驻同一张卡（t.gpu 非空）。
/// limit 是 SwiGLU 的 clamp 值。
bool gpu_swiglu_ffn(const GpuTensor& gate, const GpuTensor& up,
                    const GpuTensor& down, const float* x, float* out,
                    int32_t dim, int32_t inter, float limit,
                    std::string* error = nullptr);

}  // namespace dsv41
