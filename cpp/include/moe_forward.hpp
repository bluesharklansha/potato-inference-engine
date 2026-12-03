// ============================================================================
// moe_forward.hpp —— MoE 层的完整前向
//
// 严格对齐官方 model.py 的 MoE.forward（行 891-907）与 Expert.forward：
//
//   weights, indices = gate(x)                  sqrtsoftplus + noaux_tc
//   y = zeros(dim, fp32)
//   对每个被选中的专家 i:
//       idx, top = where(indices == i)
//       y[idx] += expert(x[idx], weights[idx, top])
//   y += shared_experts(x)                      ★ 每个 token 必过
//   return y
//
// Expert 内部（model.py Expert.forward）：
//   官方是 SwiGLU：silu(gate) * up，其中 gate 先按 swiglu_limit=10 做 clamp
//   然后 down 投影回 dim
//
//   gate_w: (dim=5120, inter=2304)     5120 -> 2304
//   up_w:   (dim=5120, inter=2304)     5120 -> 2304
//   down_w: (inter=2304, dim=5120)     2304 -> 5120
//
// 张量命名（实测 GGUF）：
//   路由专家  blk.N.ffn_{gate,up,down}_exps.weight  3 维，最后一维是专家号
//   共享专家  blk.N.ffn_{gate,up,down}_shexp.weight  2 维
//   gate 权重 blk.N.ffn_gate_inp.weight  (5120, 384) F32
//   gate 偏置 blk.N.exp_probs_b.bias     (384,)     F32
//   VL 偏置   blk.N.exp_probs_b_vl.bias  (384,)     F32  ← 图像 span 用
// ============================================================================
#pragma once

#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"
#include "moe.hpp"
#include "ops.hpp"
#include "tier_scheduler.hpp"

namespace dsv41 {

/// 前向声明（定义在 expert_stream.hpp）
class ExpertStream;

/// 前向声明（定义在 sharded_moe.hpp）
class ShardedMoE;

/// 前向声明（定义在 expert_cache.hpp）
class ExpertCache;

/// 前向声明（定义在 expert_heat.hpp）
class ExpertHeat;
class ExpertResidentPool;

/// 一个专家的三个权重
struct ExpertWeights {
    QuantWeight gate;   // dim -> inter
    QuantWeight up;     // dim -> inter
    QuantWeight down;   // inter -> dim

    [[nodiscard]] bool valid() const noexcept {
        return gate.valid() && up.valid() && down.valid();
    }
};

/// 一层 MoE 的全部权重
struct MoeWeights {
    QuantWeight gate_inp;       // (dim, n_experts) F32
    std::vector<float> bias;    // (n_experts,) F32
    std::vector<float> bias_vl; // (n_experts,) F32，可为空

    /// 路由专家的整张量（3 维），按需切片
    QuantWeight gate_exps;      // (dim, inter, n_experts)
    QuantWeight up_exps;
    QuantWeight down_exps;

    /// 共享专家（2 维）
    ExpertWeights shared;

    [[nodiscard]] bool valid() const noexcept {
        return gate_inp.valid() && !bias.empty() &&
               gate_exps.valid() && up_exps.valid() && down_exps.valid() &&
               shared.valid();
    }
};

/// 从 GGUF 载入一层 MoE 权重
///
/// store 非空时，共享专家等可常驻的权重会上传显存。
/// 路由专家（3 维、每层 384 个）**不预载**——它们按 token 动态选择，
/// 全量常驻需要 107 GiB，远超显存；由调度器按需搬运。
bool load_moe_weights(const GgufLoader& loader, int32_t layer_id,
                      MoeWeights* out, std::string* error = nullptr,
                      GpuWeightStore* store = nullptr);

/// MoE 运行参数
struct MoeParams {
    int32_t dim = 5120;
    int32_t inter_dim = 2304;
    int32_t n_experts = 384;
    int32_t n_used = 6;
    float route_scale = 1.5f;
    bool norm_topk = true;
    float gate_temp = 1.0f;
    float swiglu_limit = 10.0f;
    float norm_eps = 1e-20f;
};

/// MoE 前向的工作区
struct MoeWorkspace {
    std::vector<float> gate_logits;  // n_experts
    std::vector<float> expert_in;    // inter_dim（gate/up 的输出）
    std::vector<float> gate_out;     // inter_dim
    std::vector<float> up_out;       // inter_dim
    std::vector<float> act;          // inter_dim（SwiGLU 结果）
    std::vector<float> down_out;     // dim
    std::vector<float> row_buf;

    /// CPU 流式专家的临时缓冲（复用，避免每专家分配）
    std::vector<float> stream_scratch;      // 反量化行缓冲

    /// 可选的专家 GPU 流式执行器。
    ///
    /// 非空时路由专家走 GPU：实测单专家 IQ1_S 从 82.3 ms 降到 0.588 ms。
    /// 为空（默认）则全部走 CPU，保证测试可复现。
    ExpertStream* expert_stream = nullptr;

    /// 多卡版：每个元素对应一张卡的流式执行器。
    ///
    /// 为什么需要（B 方案）：
    ///   单个 ExpertStream 只持有一个 device_ 和一套显存缓冲，
    ///   所有专家都挤在同一张卡上。
    ///   后果一：加载时另一张卡分完自己的份额就彻底闲置，
    ///           空闲 5 秒被驱动按 idle 降到 300 MHz（实测卡0 掉到 300）。
    ///   后果二：推理时只有一张卡在算专家，吞吐受限。
    ///
    ///   改成每卡一个实例后，按专家 ID 分配，两张卡并行。
    ///
    /// 非空时优先于 expert_stream。单卡时只有一个元素，行为不变。
    std::vector<ExpertStream*> expert_streams;

    /// 强制 expert_forward 走 CPU 路径，禁止 GPU 快路径。
    ///
    /// 给「CPU lane」用：lane 的语义就是在 CPU 上算。如果它偷偷走
    /// gpu_swiglu_ffn（→ matvec_stream()），就会和主线程在同一条流、
    /// 同一个常驻池上并发 —— 实测同一份输入 l2 在 1056~1380 之间漂，
    /// 结果不可复现。置 true 后 lane 完全不碰 CUDA。
    bool force_cpu = false;

    /// 可选的六层调度器。
    ///
    /// 非空时，每层 MoE 前向会先向调度器要一份 TokenPlan：
    ///   - 哪些专家已在 L1（显存/内存常驻）-> 不需要搬
    ///   - 哪些在 L5（GGUF）-> 需要搬到 L1 的指定 unit
    /// 计划的 to_unit 会传给 ExpertStream 作为搬运目标。
    ///
    /// 为空（默认）时行为与之前逐字节一致，不产生任何调度开销。
    ShardedMoE* sharded = nullptr;

    /// 可选的专家热缓存。非空时用它做三件事：
    ///   1. 查该专家是否已在显存（命中就不搬）
    ///   2. 未命中时决定放哪张卡（多卡负载均衡）
    ///   3. 记录路由，供下一层的投机预取学习
    ExpertCache* expert_cache = nullptr;

    /// 可选的专家常驻池。非空时每层算完释放计算区。
    ExpertResidentPool* resident_pool = nullptr;

    /// 可选的专家热度表。非空时记录每次路由命中。
    /// 用于「剩余显存填满专家，优先填充被换走概率小的」。
    ExpertHeat* heat = nullptr;

    /// 本层产生的预取候选（供下一层使用）
    std::vector<PrefetchCandidate> last_prefetch;

    /// 本层最近一次的调度结果（诊断用）
    TokenPlan last_plan;
    int32_t last_layer = -1;

    /// 本 token 的预估计算耗时（秒），调度器据此决定预取能塞多少。
    /// 0 表示让调度器用保守估计。
    double step_seconds = 0.0;

    void reserve(const MoeParams& p);
};

/// 单 token 的 MoE 前向。
///
/// x:    输入，长度 dim
/// out:  输出，长度 dim
///
/// 只处理单个 token（decode 主路径）。
bool moe_forward_token(const MoeWeights& w, const MoeParams& p,
                       const float* x, MoeWorkspace* ws, float* out,
                       std::string* error = nullptr);

/// 一批 token 的 MoE 前向（S2：专家并集派任务）。
///
/// 与 moe_forward_token 的区别：那个是「1 个 token」，这里是「n_tok 个 token」。
/// 派任务机制不变 —— 仍然是逐个专家认领，只是每个专家只搬一次权重，
/// 对它名下的一批 (token, 路由权重) 各算一次。
///
///   x_all   [n_tok][x_stride]  host
///   out_all [n_tok][out_stride] host，调用方负责初值（本函数内部会清零后重写）
///
/// 前置条件不满足（无常驻池 / 无 GPU 流 / 专家放不下）时返回 false，
/// 调用方应回退到逐 token 调 moe_forward_token。
/// include_shared=false 时**不**在内部加共享专家，由调用方用每个 token
/// 自己的 MoeWorkspace 去做（与单 token 路径同构）。
/// 原因：共享专家的 expert_forward 需要 per-token 的 workspace 状态，
/// 拿调用方那个共享 ws 做会挂死（实测第一次调用就不返回）。
bool moe_forward_batch(const MoeWeights& w, const MoeParams& p,
                       const float* x_all, int32_t x_stride, int32_t n_tok,
                       MoeWorkspace* ws, float* out_all, int32_t out_stride,
                       std::string* error = nullptr,
                       bool include_shared = true);

/// 单个专家的前向：out = down(swiglu(gate(x), up(x)))
bool expert_forward(const ExpertWeights& e, const MoeParams& p,
                    const float* x, MoeWorkspace* ws, float* out,
                    std::string* error = nullptr);

/// 从整张量切出第 expert 个专家的三部分
///
/// 注意：exps 张量是 3 维 (in, out, n_experts)，
/// 用 make_weight 的 expert 参数切片。
bool slice_expert(const MoeWeights& w, int32_t expert, ExpertWeights* out,
                  std::string* error = nullptr);

}  // namespace dsv41
