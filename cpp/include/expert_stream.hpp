// ============================================================================
// expert_stream.hpp —— 路由专家的 GPU 流式执行
//
// 为什么必须做这件事：
//   实测单个 IQ1_S 专家（5120->2304）在 CPU 上要 82.3 ms，
//   而 GPU kernel 只要 0.588 ms —— **140 倍差距**。
//   每 token 有 720 次专家 matvec（6 专家 x 3 张量 x 40 层），
//   CPU 上耗时 59 秒，占了 70 秒/token 的绝大部分。
//
//   但 384 个专家 x 40 层 = 107 GiB，显存只能装 7.8 GiB，装不下。
//
// 所以：按 token 路由结果，只把命中的 6 个专家搬上显存算完就丢。
//
// 搬运成本：
//   单专家 gate 2.3 MB，ExpertMover 实测 0.02 ms（页缓存命中时）。
//   每 token 6 专家 x 3 张量 x 40 层 = 1.9 GB 搬运，
//   若真走 PCIe 2 GB/s 需 0.95 秒；
//   但 OS 页缓存会命中大部分（专家复用率高），实际远快于此。
//
// 与 ExpertMover 的分工：
//   ExpertMover  负责「显存块管理 + 异步拷贝 + ping-pong」
//   本模块       负责「给定 layer/expert，组织成一次 GPU 专家前向」
//
// 回退：
//   GPU 不可用时退回 CPU（matvec_quant），结果一致，只是慢。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "expert_slice.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"
#include "moe_forward.hpp"

namespace dsv41 {
namespace cuda {
class ExpertMover;
}  // namespace cuda

/// 专家常驻池（定义在 expert_resident.hpp）
class ExpertResidentPool;
}  // namespace dsv41

namespace dsv41 {

/// GPU 专家流的统计
struct ExpertStreamStats {
    int64_t gpu_experts = 0;      // 走了 GPU 的专家次数
    int64_t cpu_experts = 0;      // 回退 CPU 的次数
    int64_t bytes_moved = 0;      // 累计搬运字节
    /// 各 unit 被分到的专家次数（验证「拆专家到不同卡」）
    std::vector<int64_t> per_unit;
    double gpu_ms = 0.0;          // GPU 路径累计毫秒
    double cpu_ms = 0.0;          // CPU 路径累计毫秒
    int64_t serial = 0;
    /// 常驻池命中次数（peek 返回非空）
    /// 之前没统计，导致实际命中却显示「命中 0」
    int64_t resident_hits = 0;
    /// 常驻池查询次数（分母）
    int64_t resident_lookups = 0;
};

/// 路由专家的 GPU 流式执行器
///
/// 持有 ExpertMover 与每层三个张量的宿主指针。
/// 单线程使用。
class ExpertStream {
public:
    ExpertStream() = default;
    ~ExpertStream();

    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    /// 初始化。
    ///
    /// device:         用哪块卡
    /// slot_bytes:     单块显存容量（要 >= 单专家最大张量字节）
    ///
    /// 单专家 gate/up 是 5120x2304，down 是 2304x5120，
    /// 按 IQ1_S 算各 2.3 MB，所以 4 MB 够用。
    bool init(int32_t device, int64_t slot_bytes, std::string* error = nullptr);

    void shutdown();
    [[nodiscard]] bool ready() const noexcept { return mover_ != nullptr; }

    /// 一次专家前向：out = down(swiglu(gate(x), up(x)))
    ///
    /// gate/up/down: 该层专家张量的整张量视图（3 维展开）
    /// expert:       专家编号
    /// x:            输入，长度 dim
    /// out:          输出，长度 dim
    /// inter:        中间维（2304）
    /// limit:        SwiGLU 的 clamp
    ///
    /// GPU 不可用或失败时自动走 CPU。
    /// to_unit: 该专家应落到哪个 L1 单元（由六层调度给出）。
    ///
    /// -1（默认）表示不做 unit 约束，用默认设备。
    /// >=0 时若该 unit 是 GPU 且当前 mover 不在那个设备上，会切设备。
    /// 单卡环境下一步到位；多卡时这里就是「拆专家到不同卡」的落点。
    bool forward(const QuantWeight& gate, const QuantWeight& up,
                 const QuantWeight& down, int32_t expert, const float* x,
                 float* out, int32_t dim, int32_t inter, float limit,
                 int32_t n_experts, std::string* error = nullptr,
                 int32_t to_unit = -1);

    /// 批量版：一次算 n 个专家，按各自路由权重累加到 y。
    ///
    /// 与逐个 forward 的区别（这是性能关键）：
    ///   * 全部工作入队到同一条流，**只在末尾同步一次**
    ///     （原来每专家 4 次 cudaStreamSynchronize，240 专家 = 960 次/token）
    ///   * SwiGLU 在 GPU 上做（原来搬回 CPU 再搬回去，多 2 次 D2H + 1 次 H2D
    ///     和 2 次同步）
    ///   * 加权累加也在 GPU 上做，只 D2H 一次（原来每专家一次）
    ///
    /// 依赖单块 d_w_ 缓冲时，gate/up/down 的 H2D 与前一个 GEMV 在同一流上
    /// 严格有序，所以复用一块缓冲是安全的，且不需要 CPU 侧等待。
    ///
    /// 常驻池启用时返回 false（那条路径要查池，不适合这个批量循环），
    /// 调用方回退到逐个 forward。
    bool forward_batch(const QuantWeight& gate, const QuantWeight& up,
                       const QuantWeight& down, const int32_t* experts,
                       const float* weights, int32_t n, const float* x,
                       float* y, int32_t dim, int32_t inter, float limit,
                       int32_t n_experts, std::string* error = nullptr);

    /// 一个专家 × 一批 token（S2：并集调度用）。
    ///
    /// 与 forward_batch 相反：那个是「n 个专家 × 1 个 token」，这里是
    /// 「1 个专家 × n 个 token」。**权重只 acquire 一次** —— 原来每个 token
    /// 各 acquire 一次，miss 时就是 n 份 PCIe 流量；并集方案下每个专家只搬
    /// 一次，仿真 n=128 时流量降到 42%。
    ///
    /// 全 device 指针：整批只在两头各传一次，每个专家零 H2D/D2H。
    ///   d_x_all   [n_tok][x_stride]   device
    ///   tok/wts   [n_tok]             host
    ///   d_out_all [n_tok][out_stride] device，**累加**（MoE 对专家求和）
    ///
    /// 常驻池放不下时返回 false，调用方回退逐 token 路径。
    bool forward_multi_x(const QuantWeight& gate, const QuantWeight& up,
                         const QuantWeight& down, int32_t expert,
                         const float* d_x_all, int32_t x_stride,
                         const int32_t* tok, const float* wts, int32_t n_tok,
                         float* d_out_all, int32_t out_stride, int32_t dim,
                         int32_t inter, float limit, int32_t n_experts,
                         std::string* error = nullptr);

    /// 设置专家常驻池（可空）。
    ///
    /// 非空时：专家张量先尝试常驻，命中则跳过 H2D。
    /// 池的总容量由调用方决定（例如用掉闲置显存）。
    /// 投机预取：把 ids 里的专家权重**异步**装进常驻池，走独立的拷贝流，
    /// 发完立即返回，不等待、不参与计算。
    ///
    /// 用途：用「上一 token 同层 u 本 token 上一层」预测下一层要算哪些专家。
    /// [PREDICT] 埋点实测这个并集平均命中 65%（后半段 70~80%），
    /// 命中的那部分 H2D 直接消失。
    ///
    /// 为什么必须独立流：和关键路径共用会让真实拷贝排在预取后面。
    /// n_exp 是路由专家总数（384），用来把张量切成每专家一段。
    void prefetch_experts(const QuantWeight& gate_exps,
                          const QuantWeight& up_exps,
                          const QuantWeight& down_exps, int32_t n_exp,
                          const int32_t* ids, int32_t n);

    /// 取常驻池（投机预取要直接调池的 prefetch_async）
    [[nodiscard]] ExpertResidentPool* resident_pool() const noexcept {
        return resident_;
    }

    void set_resident_pool(ExpertResidentPool* pool) noexcept {
        resident_ = pool;
    }

    /// 本层号（常驻池按 (layer, expert, tag) 索引）。
    /// 由调用方在每次 forward 前设置。
    void set_layer(int32_t layer) noexcept { layer_ = layer; }


    /// 设置 unit -> 设备映射（多卡用）。
    /// 传空表示所有 unit 都用初始化时的 device。
    void set_unit_devices(std::vector<int32_t> map) {
        unit_devices_ = std::move(map);
    }

    /// 本流绑定的 CUDA 设备号（-1 表示未初始化）。
    [[nodiscard]] int32_t device() const noexcept { return device_; }

    [[nodiscard]] const ExpertStreamStats& stats() const noexcept {
        return stats_;
    }

    [[nodiscard]] std::string describe() const;

private:
    /// 走 GPU 的单专家前向
    bool forward_gpu(const QuantWeight& gate, const QuantWeight& up,
                     const QuantWeight& down, int32_t expert, const float* x,
                     float* out, int32_t dim, int32_t inter, float limit,
                     int32_t n_experts, std::string* error);

    /// 走 CPU 的单专家前向（回退）
    bool forward_cpu(const QuantWeight& gate, const QuantWeight& up,
                     const QuantWeight& down, int32_t expert, const float* x,
                     float* out, int32_t dim, int32_t inter, float limit,
                     int32_t n_experts, std::string* error);

    cuda::ExpertMover* mover_ = nullptr;
    ExpertResidentPool* resident_ = nullptr;
    int32_t layer_ = -1;
    int32_t device_ = -1;
    int64_t slot_bytes_ = 0;

    /// unit 编号 -> CUDA 设备号。由 set_unit_devices 填写。
    /// 单卡时为空，所有 unit 都映射到 device_。
    std::vector<int32_t> unit_devices_;

    // 复用的宿主缓冲
    std::vector<float> host_gate_;
    std::vector<float> host_up_;
    std::vector<float> host_act_;
    std::vector<float> row_scratch_;

    // 复用的显存缓冲。
    //
    // 必须持久持有：早期版本每次专家前向都 cudaMalloc/cudaFree 5 块，
    // 实测 7.02 ms 里有 5.2 ms 是分配开销（3 次 GEMV 只占 1.8 ms）。
    void* d_x_ = nullptr;    // 输入向量
    void* d_y_ = nullptr;    // 中间结果（gate/up 输出、down 输入）
    void* d_g_ = nullptr;    // gate 输出
                             // 独立于 d_y_：让 gate/up 的 kernel 连发，
                             // 避免中间插 D2H 触发 mmap 缺页
    void* d_out_ = nullptr;  // down 输出
    // 三块分开的权重暂存，按 tag 区分。
    //
    // 为什么不能共用一块（实测 20 次 3 次出错）：
    //   matvec_stream 用 cudaStreamNonBlocking 创建，不与默认流隐式同步。
    //   forward_gpu 里三个 GEMV 连发：
    //     cudaMemcpy(d_w_, gate, H2D); gemv(gate);
    //     cudaMemcpy(d_w_, up,   H2D);   <- 覆盖，而 GEMV(gate) 可能还在读
    //   cudaStreamSynchronize 只在三个 GEMV 全发完之后才做，来不及。
    //
    //   改成阻塞式流能修好，但同步开销让 e2e 从 1.55 s/token 退化到 3.63。
    //
    //   分块后同一专家内互不覆盖；跨专家之间上一次 GEMV 已被 sync 等完。
    void* d_w_ = nullptr;          // 回退路径（三块分配失败时用）
    void* d_w_gate_ = nullptr;
    void* d_w_up_ = nullptr;
    void* d_w_down_ = nullptr;
    void* d_acc_ = nullptr;   // forward_batch 的 GPU 累加器（dim 个 float）
    void* d_act_ = nullptr;   // forward_batch 的 swiglu 输出（inter 个 float）
    int32_t cap_io_ = 0;     // d_y_/d_out_ 的 float 容量
    int64_t cap_w_ = 0;      // d_w_ 的字节容量

    ExpertStreamStats stats_;
    void* prefetch_stream_ = nullptr;   // 投机预取的独立拷贝流
    int32_t exps_n_exp_ = -1;      // 缓存的专家总数
    int64_t exps_bytes_[3] = {0, 0, 0};  // 每专家每张量的字节数
};

}  // namespace dsv41
