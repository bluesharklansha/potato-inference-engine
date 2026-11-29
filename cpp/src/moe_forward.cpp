// ============================================================================
// moe_forward.cpp
// ============================================================================
#include "cpu_stream.hpp"
#include "moe_forward.hpp"
#include "cpu_lane_pool.hpp"

#include "simd.hpp"
#include "gpu_weights.hpp"
#include "block_forward.hpp"

#include <chrono>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <vector>

#include "expert_stream.hpp"
#include "expert_cache.hpp"
#include "expert_heat.hpp"
#include "expert_resident.hpp"
#include "sharded_moe.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <thread>
#include <cstring>

namespace dsv41 {

namespace {

/// 从一维 F32 张量取向量（norm / bias / sink 这类）
bool load_f32_vec(const GgufLoader& loader, const std::string& name,
                  std::vector<float>* dst) {
    QuantWeight t;
    if (!weight_by_name(loader, name, &t)) return false;
    const int64_t n = t.n_in * t.n_out;
    if (n <= 0) return false;
    dst->assign(static_cast<size_t>(n), 0.0f);
    return dequant_row(t, 0, dst->data());
}

}  // namespace

bool load_moe_weights(const GgufLoader& loader, int32_t layer_id,
                      MoeWeights* out, std::string* error,
                      GpuWeightStore* store) {
    if (!out) return false;
    const std::string p = "blk." + std::to_string(layer_id) + ".";

    auto fail = [&](const std::string& what) {
        if (error) *error = p + what;
        return false;
    };

    if (!weight_by_name(loader, p + "ffn_gate_inp.weight", &out->gate_inp))
        return fail("缺少 ffn_gate_inp.weight");

    if (!load_f32_vec(loader, p + "exp_probs_b.bias", &out->bias))
        return fail("缺少 exp_probs_b.bias");

    // VL 偏置是可选的（纯文本推理用不到）
    out->bias_vl.clear();
    (void)load_f32_vec(loader, p + "exp_probs_b_vl.bias", &out->bias_vl);

    if (!weight_by_name(loader, p + "ffn_gate_exps.weight", &out->gate_exps))
        return fail("缺少 ffn_gate_exps.weight");
    if (!weight_by_name(loader, p + "ffn_up_exps.weight", &out->up_exps))
        return fail("缺少 ffn_up_exps.weight");
    if (!weight_by_name(loader, p + "ffn_down_exps.weight", &out->down_exps))
        return fail("缺少 ffn_down_exps.weight");

    if (!weight_by_name(loader, p + "ffn_gate_shexp.weight", &out->shared.gate))
        return fail("缺少 ffn_gate_shexp.weight");
    if (!weight_by_name(loader, p + "ffn_up_shexp.weight", &out->shared.up))
        return fail("缺少 ffn_up_shexp.weight");
    if (!weight_by_name(loader, p + "ffn_down_shexp.weight", &out->shared.down))
        return fail("缺少 ffn_down_shexp.weight");

    // GPU 常驻：只挂共享专家与 gate。
    // 路由专家的 3 维整张量体积太大（每层 2.7 GB），不预载。
    if (store && store->ready()) {
        auto attach = [&](const char* suffix, QuantWeight* w) {
            if (const GpuTensor* g = store->ensure(loader, p + suffix, nullptr)) {
                w->gpu = g;
            }
        };
        // 注：gate_inp 是 F32（5120x384），曾尝试常驻 GPU，**实测更慢**
        // （端到端 26.2s -> 39.3s）。原因是它只有 384 行，
        // kernel 只发 384 个 block，GPU 占用率太低，抵消了收益。
        // 所以这里不挂 gate_inp，让它继续走 CPU。
        attach("ffn_gate_shexp.weight", &out->shared.gate);
        attach("ffn_up_shexp.weight", &out->shared.up);
        attach("ffn_down_shexp.weight", &out->shared.down);
    }

    return true;
}

bool slice_expert(const MoeWeights& w, int32_t expert, ExpertWeights* out,
                  std::string* error) {
    if (!out) return false;
    constexpr int64_t kExpertsCheck = 384;
    if (expert < 0 || expert >= kExpertsCheck) {
        if (error) *error = "专家编号越界：" + std::to_string(expert);
        return false;
    }

    // make_weight 对 3 维张量已把 n_out 展开成 out_per_expert * n_experts。
    // 所以每专家的行数 = n_out / n_experts，字节偏移 = expert * 行数 * 行字节。
    //
    // 用 expected_n_out / kExperts 反推会依赖外部常量；
    // 这里改成从三张量的公共结构推断：gate 与 up 的 out 维度相同，
    // down 的 in 维度等于 gate/up 的 out 维度。
    //
    // 最简单可靠的做法：让调用方传入 n_experts。
    // 为避免改接口，这里用「gate 与 up 的 n_out 必须相等」做一致性检查，
    // 并直接除以下面这个从 MoE 配置来的常数。
    constexpr int64_t kExperts = 384;   // V4.1 固定，见 config.json

    if (w.gate_exps.n_out % kExperts != 0 || w.up_exps.n_out % kExperts != 0 ||
        w.down_exps.n_out % kExperts != 0) {
        if (error) {
            *error = "exps 张量的 n_out 不能被专家数 " +
                     std::to_string(kExperts) + " 整除";
        }
        return false;
    }

    auto slice_one = [&](const QuantWeight& src, QuantWeight* dst) -> bool {
        const int64_t rpe = src.n_out / kExperts;
        const int64_t rb = src.row_bytes();
        if (rb <= 0 || rpe <= 0) return false;
        dst->type_id = src.type_id;
        dst->n_in = src.n_in;
        dst->n_out = rpe;
        dst->data = src.data + static_cast<int64_t>(expert) * rpe * rb;
        return true;
    };

    if (!slice_one(w.gate_exps, &out->gate)) {
        if (error) *error = "gate_exps 切片失败";
        return false;
    }
    if (!slice_one(w.up_exps, &out->up)) {
        if (error) *error = "up_exps 切片失败";
        return false;
    }
    if (!slice_one(w.down_exps, &out->down)) {
        if (error) *error = "down_exps 切片失败";
        return false;
    }
    return true;
}

void MoeWorkspace::reserve(const MoeParams& p) {
    gate_logits.resize(static_cast<size_t>(p.n_experts));
    expert_in.resize(static_cast<size_t>(p.inter_dim));
    gate_out.resize(static_cast<size_t>(p.inter_dim));
    up_out.resize(static_cast<size_t>(p.inter_dim));
    act.resize(static_cast<size_t>(p.inter_dim));
    down_out.resize(static_cast<size_t>(p.dim));
    row_buf.resize(static_cast<size_t>(std::max(p.dim, p.inter_dim)));
}

namespace {
int64_t g_expert_forward_gpu = 0;
int64_t g_expert_forward_cpu = 0;
}  // namespace

namespace {

// ---- socket（processor group）感知 ----
//
// 一个专家的 8.70 MiB 必须整个留在单侧 L3（E5-2696 v3 每路 45 MB）才能
// 跨 token 复用。切到两个 socket 上，两侧 L3 各装一半，同一专家的 RAM
// 流量翻倍 —— 实测 8 线程 2003 ms vs 36 线程 4153 ms。
//
// Windows 在 >64 逻辑核时把 CPU 分成多个 processor group，一路一个。
#ifdef _WIN32
#define DSV41_HAS_WIN 1
#endif

#ifdef DSV41_HAS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

struct SocketTopo {
    int32_t groups = 0;
    WORD group_id[4] = {0, 0, 0, 0};
    KAFFINITY mask[4] = {0, 0, 0, 0};
};

inline const SocketTopo& socket_topo() {
    static const SocketTopo t = [] {
        SocketTopo r{};
#ifdef DSV41_HAS_WIN
        DWORD len = 0;
        if (GetLogicalProcessorInformationEx(RelationGroup, nullptr, &len) &&
            len > 0) {
            std::vector<char> buf(static_cast<size_t>(len));
            if (GetLogicalProcessorInformationEx(
                    RelationGroup,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                        buf.data()),
                    &len)) {
                const auto* p =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                        buf.data());
                const GROUP_RELATIONSHIP& g = p->Group;
                const int32_t n = static_cast<int32_t>(g.ActiveGroupCount);
                r.groups = n < 4 ? n : 4;
                for (int32_t i = 0; i < r.groups; ++i) {
                    r.group_id[i] = static_cast<WORD>(i);
                    r.mask[i] = g.GroupInfo[i].ActiveProcessorMask;
                }
            }
        }
#endif
        return r;
    }();
    return t;
}

/// 把**当前线程**绑到第 gi 个 socket 的核上。失败就保持不绑（不致命）。
inline void bind_to_group(int32_t gi) {
    // DSV41_NO_BIND=1 可关闭绑核（排查用：怀疑 SetThreadGroupAffinity
    // 影响了同进程 CUDA 驱动轮询线程的调度）
    static const bool kNoBind = (std::getenv("DSV41_NO_BIND") != nullptr);
    if (kNoBind) return;
#ifdef DSV41_HAS_WIN
    const SocketTopo& t = socket_topo();
    if (t.groups <= 1) return;               // 单路：不需要绑
    if (gi < 0 || gi >= t.groups) return;
    GROUP_AFFINITY ga{};
    ga.Group = t.group_id[gi];
    ga.Mask = t.mask[gi];
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
    (void)gi;
#endif
}

/// 按输出行并行跑一次 cpu_stream_matvec。
///
/// gate / up / down 的每一行都是独立点积，所以按行切分不需要任何同步。
/// 每个线程用自己的 scratch（cpu_stream_matvec 会写它，共享会导致竞态）。

void par_matvec(const QuantWeight& w, const float* x, float* y,
                int32_t n_threads, const CpuStreamConfig& cfg,
                int32_t gi = -1) {
    const int64_t rows = w.n_out;
    const int64_t rb = w.row_bytes();
    int32_t t_count = n_threads;
    if (t_count > rows) t_count = static_cast<int32_t>(rows);
    // 用 matvec_quant 而不是 cpu_stream_matvec。
    //
    // 依据（diag_cpu_stream 实测，同一张量 blk.0.ffn_gate_exps 2304x5120 IQ2_XXS）：
    //     matvec_quant       24.84 ms
    //     cpu_stream_matvec  35.45 ms      <- 慢 1.43 倍
    //   数值一致（L2 1.4e-06，0/2304 元素超 1e-4）。
    //
    // 而预取距离（_mm_prefetch）实测**完全无效**（diag_cpu_prefetch：dist 0→64 耗时
    // 都在 37~39 ms，±2%），有效带宽仅 0.09 GB/s vs DDR4 单路理论 68 GB/s ——
    // 这条路径是**算力瓶颈**，优化方向只能是换更快的解码 kernel，不是内存预取。
    // 两条 CPU 路径可选：
    //   cpu_stream_matvec（默认）—— 通用「反量化到 buf 再点积」
    //   matvec_quant（DSV41_CPU_USE_MQ=1）—— linear.cpp 里那条
    //
    // bench 上 matvec_quant 快 1.43 倍（24.84 vs 35.45 ms，同一张量），
    // 但端到端不完全一致：
    //     experts: 线程8  2003 -> 3343（变差）
    //              线程18 5090 -> 2918（变好）
    //              线程36 4153 -> 4314（不变）
    // 所以默认沿用原路径，避免回归。
    static const bool kUseMq = (std::getenv("DSV41_CPU_USE_MQ") != nullptr);
    auto run_rows = [&w, &x, y, rb](int64_t r0, int64_t r1) {
        QuantWeight sub = w;
        sub.data = w.data + r0 * rb;
        sub.n_out = r1 - r0;
        // thread_local：一个专家要跑 24 次（3 张量 x 8 线程），
        // 原来每次都新建一个空 vector
        static thread_local std::vector<float> scratch;
        if (kUseMq) {
            matvec_quant(sub, x, y + r0, &scratch);
        } else {
            static const CpuStreamConfig kCfg{};
            cpu_stream_matvec(sub, x, y + r0, &scratch, kCfg);
        }
    };

    if (t_count <= 1 || rows <= 0) {
        run_rows(0, rows);
        return;
    }
    // 用持久线程池，不再每专家 spawn。
    // 绑核默认关闭：实测 SetThreadGroupAffinity 会让 CUDA 驱动线程抢不到核
    // （shared 21 ms -> 8836 ms）。要试就设 DSV41_CPU_BIND=1。
    static const bool kBind = (std::getenv("DSV41_CPU_BIND") != nullptr);
    CpuLanePool::instance(gi).run(t_count, [&](int32_t t) {
        if (kBind) bind_to_group(gi);
        const int64_t r0 = rows * t / t_count;
        const int64_t r1 = rows * (t + 1) / t_count;
        run_rows(r0, r1);
    });
}

/// 一次 run() 里同时算 gate 和 up（同形状、同一份 x）。
///
/// gate 与 up 的每一行都是彼此独立的点积，合并到一次 run 里不改变任何
/// 一行的累加顺序 -> 结果与分别调用 par_matvec 逐位相同。
/// 收益：少一次「通知-等待」往返，而且 8 个线程各自把 gate 的一段和 up 的
/// 一段接着做，x 的那 20 KiB 一直留在 L1/L2。
void par_matvec2(const QuantWeight& wa, const QuantWeight& wb, const float* x,
                 float* ya, float* yb, int32_t n_threads,
                 const CpuStreamConfig& cfg, int32_t gi = -1) {
    (void)cfg;   // 与 par_matvec 一致：统一用默认 CpuStreamConfig
    const int64_t rows = wa.n_out;
    const int64_t rb = wa.row_bytes();
    int32_t t_count = n_threads;
    if (t_count > rows) t_count = static_cast<int32_t>(rows);
    static const CpuStreamConfig kCfg{};
    auto run_rows = [&x, rb](const QuantWeight& w, float* y, int64_t r0,
                             int64_t r1) {
        QuantWeight sub = w;
        sub.data = w.data + r0 * rb;
        sub.n_out = r1 - r0;
        static thread_local std::vector<float> scratch;
        cpu_stream_matvec(sub, x, y + r0, &scratch, kCfg);
    };
    if (t_count <= 1 || rows <= 0) {
        run_rows(wa, ya, 0, rows);
        run_rows(wb, yb, 0, rows);
        return;
    }
    CpuLanePool::instance(gi).run(t_count, 2 * t_count, [&](int32_t t) {
        const int32_t i = (t < t_count) ? t : (t - t_count);
        const int64_t r0 = rows * i / t_count;
        const int64_t r1 = rows * (i + 1) / t_count;
        if (t < t_count) {
            run_rows(wa, ya, r0, r1);
        } else {
            run_rows(wb, yb, r0, r1);
        }
    });
}

/// 多线程版单专家 FFN（gate -> swiglu -> down）。
bool cpu_expert_mt(const ExpertWeights& e, const MoeParams& p, const float* x,
                   float* out, int32_t n_threads, int32_t force_group = -1) {
    static const CpuStreamConfig kCfg{};
    if (!e.valid() || x == nullptr || out == nullptr) return false;

    // 每个专家整体落到一个 socket（按调用轮转），组内再按行切。
    // 这样该专家的 8.70 MiB 只在一个 L3 里被读，能跨 token 复用。
    static std::atomic<int32_t> g_rr{0};
    int32_t gi = force_group;
    if (gi < 0) {
        const SocketTopo& topo = socket_topo();
        if (topo.groups > 1) {
            gi = g_rr.fetch_add(1, std::memory_order_relaxed) % topo.groups;
        }
    }

    std::vector<float> hg(static_cast<size_t>(p.inter_dim), 0.0f);
    std::vector<float> hu(static_cast<size_t>(p.inter_dim), 0.0f);

    par_matvec2(e.gate, e.up, x, hg.data(), hu.data(), n_threads, kCfg, gi);

    // SwiGLU（官方 model.py:847-850）
    //   up   = clamp(up, -limit, +limit)
    //   gate = clamp(gate, max=limit)
    //   x = silu(gate) * up
    const float limit = p.swiglu_limit;
    for (int32_t i = 0; i < p.inter_dim; ++i) {
        float gg = hg[static_cast<size_t>(i)];
        float uu = hu[static_cast<size_t>(i)];
        if (limit > 0.0f) {
            if (gg > limit) gg = limit;
            if (uu > limit) uu = limit;
            if (uu < -limit) uu = -limit;
        }
        hg[static_cast<size_t>(i)] =
            (gg / (1.0f + std::exp(-gg))) * uu;
    }

    par_matvec(e.down, hg.data(), out, n_threads, kCfg, gi);
    return true;
}

}  // namespace

bool expert_forward(const ExpertWeights& e, const MoeParams& p,
                    const float* x, MoeWorkspace* ws, float* out,
                    std::string* error) {
    if (!e.valid() || !x || !ws || !out) {
        if (error) *error = "expert_forward 参数为空";
        return false;
    }

    // GPU 快路径：三段共用一次同步。
    //
    // 逐段调用 matvec_quant 会做 3 轮「H2D + GEMV + D2H + 流同步」，
    // 共享专家每层都走这条路，40 层累积明显。
    if (e.gate.gpu && e.up.gpu && e.down.gpu) {
        if (gpu_swiglu_ffn(*e.gate.gpu, *e.up.gpu, *e.down.gpu, x, out, p.dim,
                           p.inter_dim, p.swiglu_limit, error)) {
            ++g_expert_forward_gpu;
            return true;
        }
        // GPU 失败则退回逐段（不清 error，让下面覆盖）
        if (error) error->clear();
    }
    ++g_expert_forward_cpu;

    // 多线程 CPU 专家前向（DSV41_CPU_THREADS=N，0/未设 = 走原单线程路径）。
    // 单线程实测 35.7 ms/专家，瓶颈是 IQ1_S 解码算力，而机器有 72 个逻辑核。
    {
        static const int32_t kCpuThreads = [] {
            const char* v = std::getenv("DSV41_CPU_THREADS");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        // 不限制 type_id：cpu_stream_matvec 的通用路径支持任意量化类型
        // （走 dequant_block）。之前误以为专家是 IQ1_S(19)，实际是 Q6_K(14)，
        // 结果 MT 路径从未被调用，实测 8/18 线程与 1 线程完全一样。
        if (kCpuThreads > 1) {
            if (cpu_expert_mt(e, p, x, out, kCpuThreads)) return true;
        }
    }

    // ---- CPU 流式快速路径 ----
    //
    // 用 IQ1_S 融合 kernel（反量化 + 点积在同一次循环，不落中间缓冲，
    // 带 _mm_prefetch 预取）。实测单张量 42 ms -> 8 ms，5.25x，
    // L2 相对误差 4.8e-07。
    //
    // 只在三个张量类型一致且受支持时启用，否则退回通用路径。
    //
    // 性能注意：getenv 是系统调用级开销，必须缓存。
    // 之前每专家调一次 getenv + 每次构造 vector，A/B 实测比不开还慢 26%。
    static const bool kUseCpuStream = (std::getenv("DSV41_NO_CPU_STREAM") == nullptr);
    if (kUseCpuStream && e.gate.type_id == 19 && e.up.type_id == 19 &&
        e.down.type_id == 19) {
        // 复用 workspace 的缓冲，避免每次分配
        if (ws->stream_scratch.size() <
            static_cast<size_t>(std::max(p.dim, p.inter_dim))) {
            ws->stream_scratch.resize(
                static_cast<size_t>(std::max(p.dim, p.inter_dim)));
        }
        static const CpuStreamConfig kCfg{};
        if (cpu_stream_expert(e.gate, e.up, e.down, 0, 1, x, out, p.dim,
                              p.inter_dim, p.swiglu_limit,
                              &ws->stream_scratch, kCfg)) {
            return true;
        }
        // 失败则退回下面的通用路径
        if (error) error->clear();
    }

    // gate: dim -> inter
    if (!matvec_quant(e.gate, x, ws->gate_out.data(), &ws->row_buf)) {
        if (error) *error = "expert gate matvec 失败";
        return false;
    }
    // up: dim -> inter
    if (!matvec_quant(e.up, x, ws->up_out.data(), &ws->row_buf)) {
        if (error) *error = "expert up matvec 失败";
        return false;
    }
    // SwiGLU with clamp
    swiglu(ws->gate_out.data(), ws->up_out.data(), ws->act.data(),
           p.inter_dim, p.swiglu_limit);

    // down: inter -> dim
    if (!matvec_quant(e.down, ws->act.data(), out, &ws->row_buf)) {
        if (error) *error = "expert down matvec 失败";
        return false;
    }
    return true;
}


// ============================================================================
// 路由专用：gate_inp 的并行 matvec + 无分配 top-k 选择
//
// ---- 归因（tools/diag_route_bench.cpp，真实 GGUF，40 层整轮扫略）----
//   moe_route_ms ≈ 33 ms/token，拆开是：
//     gate_inp matvec   ≈ 32.4 ms   （99%）
//     sqrtsoftplus       ≈ 0.37 ms
//     top-6 选择          ≈ 0.07 ms
//     bias / 分配 / 其它   ≈ 0.17 ms
//
//   单层 gate_inp 是 5120x384 F32 = 7.86 MB，40 层 314 MB/token，
//   实测有效带宽 9.5 GB/s —— 单核读带宽已经打满。
//   证据：4 路累加器只快 1%，软件预取只快 0%，说明是**纯字节/秒**瓶颈，
//   不是 FMA 吞吐（所谓 2.2 GFLOP/s 是假象，真正的上限是访存）。
//
// ---- 办法：按行切给多线程 ----
//   每行的点积算术与 linear.cpp matvec_quant 的 F32 分支逐条对应
//   （同样的 2 路 __m256 累加器、同样的 16 元素步长、同样的水平求和顺序），
//   所以 384 个 logits 逐位不变 → 选出的 top-6 与权重逐位不变。
//   实测（min-of-9，old/new 交替）：33 ms → 6.9 ms（4.7x，45 GB/s）。
//
// ---- 绑核的坑 ----
//   本机是双路 Xeon（两个 socket 各 128 GB DIMM，内存并不缺），
//   但按核号硬绑会踩坑：绑在核 0..35 只有 18 GB/s，
//   绑在 36..71 或干脆不绑核能到 45 GB/s。
//   这是 Windows 处理器组 / NUMA 放置的问题，与内存容量无关。
//   所以这里**不绑核**，交给调度器去挑当前最快的那组核。
// ============================================================================
namespace {

/// gate_inp 的单行点积。
///
/// 算术必须与 linear.cpp matvec_quant 的 F32 分支完全一致：
/// 2 路 __m256 累加器、i 每次 +16、acc0+acc1 → lo+hi → hadd → hadd。
/// 任何一步换了顺序，logits 末位就会变，路由随之改变。
inline float gate_dot_f32(const float* DSV41_RESTRICT row,
                          const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#ifdef DSV41_HAVE_AVX2
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m256 r0 = _mm256_loadu_ps(row + i);
            const __m256 r1 = _mm256_loadu_ps(row + i + 8);
            const __m256 x0 = _mm256_loadu_ps(x + i);
            const __m256 x1 = _mm256_loadu_ps(x + i + 8);
            acc0 = _mm256_fmadd_ps(r0, x0, acc0);
            acc1 = _mm256_fmadd_ps(r1, x1, acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        acc = _mm_cvtss_f32(s4);
    }
#endif
    for (; i < n; ++i) acc += row[i] * x[i];
    return acc;
}

/// 自旋轮数：先 _mm_pause 这么多次，还没新活就转到条件变量上睡。
/// route 之间隔着几十毫秒（专家在 GPU 上跑），一直自旋等于白烧掉
/// 十几个核；但睡下去一次唤醒要十几微秒，40 层就是 0.5-1 ms，
/// 所以先用短自旋把「紧接着又来一次」的情况吃掉。
int kRouteSpin = 6000;

/// 持久线程池，主线程自己也是 0 号 worker。
///
/// 为什么不每次 std::thread：每 token 40 次调用，一次创建 16 个线程
/// 大约 0.3-1 ms，收益全被吃掉。
class RoutePool {
public:
    void start(int n_threads) {
        if (!workers_.empty()) return;
        n_ = std::max(1, n_threads);
        for (int i = 1; i < n_; ++i) {
            workers_.emplace_back([this, i]() { worker(i); });
        }
    }

    [[nodiscard]] int size() const noexcept { return n_; }

    /// 发布一次任务：主线程算自己那份，再等其余线程。
    void run(const std::function<void(int)>& f) {
        if (n_ <= 1) {
            f(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = f;
            done_.store(0, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        f(0);
        while (done_.load(std::memory_order_acquire) < n_ - 1) _mm_pause();
    }

private:
    void worker(int id) {
        uint64_t my = 0;
        for (;;) {
            int spins = 0;
            for (;;) {
                if (epoch_.load(std::memory_order_acquire) != my) break;
                if (++spins > kRouteSpin) {
                    std::unique_lock<std::mutex> lk(m_);
                    cv_.wait(lk, [&] {
                        return epoch_.load(std::memory_order_acquire) != my;
                    });
                    break;
                }
                _mm_pause();
            }
            my = epoch_.load(std::memory_order_acquire);
            fn_(id);
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    int n_ = 1;
    std::function<void(int)> fn_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_{0};
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
};

/// 线程数：默认 hw/2 但不超过 16（16 线程已 45 GB/s，再多只是噪声）。
/// 可用 DSV41_ROUTE_THREADS 覆盖；DSV41_ROUTE_MT=0 完全关掉并行路径。
int route_thread_count() {
    // 自旋轮数也可调。诊断用：给个很大的值等于「永不睡」，
    // 等价于台架里的全自旋池，用来量出条件变量唤醒的成本。
    if (const char* sp = std::getenv("DSV41_ROUTE_SPIN")) {
        const int v = std::atoi(sp);
        if (v > 0) kRouteSpin = v;
    }
    static const int n = [] {
        if (const char* s = std::getenv("DSV41_ROUTE_THREADS")) {
            const int v = std::atoi(s);
            if (v > 0) return v;
        }
        const unsigned hw = std::thread::hardware_concurrency();
        int t = (hw == 0) ? 4 : static_cast<int>(hw / 2);
        if (t > 16) t = 16;
        if (t < 1) t = 1;
        return t;
    }();
    return n;
}

bool route_mt_enabled() {
    static const bool on = (std::getenv("DSV41_ROUTE_MT") == nullptr);
    return on;
}

/// 进程级单例。故意 new 出来不释放：析构顺序出问题会让 worker
/// 在静态析构期间读到已经销毁的闭包。
RoutePool& route_pool() {
    static RoutePool* p = [] {
        auto* q = new RoutePool();
        q->start(route_thread_count());
        return q;
    }();
    return *p;
}

/// 是否把 gate_inp 拷进进程常驻缓冲（DSV41_ROUTE_PIN=0 可关）
bool route_pin_enabled() {
    static const bool on = [] {
        const char* s = std::getenv("DSV41_ROUTE_PIN");
        return (s == nullptr) || (std::atoi(s) != 0);
    }();
    return on;
}

/// gate_inp 常驻副本。
///
/// 为什么要搬：这 314 MB 原本是 mmap 的文件页，归系统文件缓存管。
/// 本机同时跑着 VMware / Resilio / 几个 harness 进程，233 GB 的模型
/// 会把页缓存反复顶掉 —— 实测过一次「40 层预热扫略」花了 **166 秒**
/// （≈2 MB/s），而页热时只要 **0.17 秒**，差三个数量级。
/// 同一份字节拷进进程自己的堆缓冲（314 MB / 256 GB 内存，可以忽略），
/// 就只受工作集管理，不会被文件缓存回收顺手丢掉。
///
/// 拷的是**完全相同的字节**，而且之后 matvec 读的仍然是同样的地址布局，
/// 所以 384 个 logits 逐位不变。
const float* gate_inp_resident(const QuantWeight& w) {
    const size_t n =
        static_cast<size_t>(w.n_in) * static_cast<size_t>(w.n_out);
    // 小张量不值得搬（单测里常见 384x5120 以下的自造权重）
    if (!route_pin_enabled() || w.type_id != 0 || n < (size_t{1} << 18)) {
        return nullptr;
    }
    struct Slot {
        const void* src = nullptr;
        std::vector<float> buf;
    };
    static constexpr int kMax = 160;
    static Slot slots[kMax];
    static int used = 0;
    static std::mutex mu;
    static int64_t bytes = 0;
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < used; ++i) {
        if (slots[i].src == static_cast<const void*>(w.data)) {
            return slots[i].buf.data();
        }
    }
    if (used >= kMax) return nullptr;
    Slot& s = slots[used];
    s.buf.resize(n);
    std::memcpy(s.buf.data(), w.data, n * sizeof(float));
    s.src = static_cast<const void*>(w.data);
    ++used;
    bytes += static_cast<int64_t>(n * sizeof(float));
    if (used <= 3 || used % 10 == 0) {
        std::fprintf(stderr,
                     "[ROUTE] gate_inp 常驻副本：%d 层，累计 %.1f MB\n", used,
                     static_cast<double>(bytes) / 1e6);
    }
    return s.buf.data();
}

/// gate_inp 的 matvec（并行，逐位一致）。
///
/// 只有 F32（type 0）走这里，其它类型/形状一律回 matvec_quant。
/// 首次调用会与 matvec_quant 做一次逐位自检：万一日后 linear.cpp 的
/// 算术被改动，这里会静默退回串行，而不是悄悄改掉模型输出。
bool gate_matvec_route(const QuantWeight& w, const float* x, float* y,
                       std::vector<float>* scratch) {
    if (!route_mt_enabled() || w.type_id != 0 || w.n_in <= 0 || w.n_out <= 0 ||
        (w.n_in & 15) != 0) {
        return matvec_quant(w, x, y, scratch);
    }
    RoutePool& pool = route_pool();
    const int nt = pool.size();
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    if (nt <= 1 || n_out < nt) return matvec_quant(w, x, y, scratch);

    static int mode = 0;   // -1 串行 / 0 未定 / 1 并行
    if (mode < 0) return matvec_quant(w, x, y, scratch);

    const int32_t per = (n_out + nt - 1) / nt;
    const float* base = reinterpret_cast<const float*>(w.data);
    if (const float* res = gate_inp_resident(w)) base = res;
    pool.run([&](int t) {
        const int32_t o0 = static_cast<int32_t>(t) * per;
        const int32_t o1 = std::min<int32_t>(n_out, o0 + per);
        const float* row = base + static_cast<int64_t>(o0) * n_in;
        for (int32_t o = o0; o < o1; ++o, row += n_in) {
            y[o] = gate_dot_f32(row, x, n_in);
        }
    });
    if (mode == 1) return true;

    std::vector<float> ref(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> sc;
    const bool same =
        matvec_quant(w, x, ref.data(), &sc) &&
        std::memcmp(ref.data(), y, sizeof(float) * static_cast<size_t>(n_out)) == 0;
    mode = same ? 1 : -1;
    std::fprintf(stderr, "[ROUTE] 并行 gate matvec 自检：%s（%d 线程）\n",
                 same ? "逐位一致" : "不一致，退回串行", nt);
    if (same) return true;
    return matvec_quant(w, x, y, scratch);
}

/// 与 moe.cpp::route_token 逐位一致，但去掉 3 次 vector 分配，
/// 并把 384 选 6 的 partial_sort 换成一次线性扫描 + 6 元有序插入。
///
/// 比较规则与 partial_sort 的比较器完全等价：
///   分数大者优先；同分取专家编号小的。
/// （线性扫描里「严格大于才前移」正好实现同分保持先到者，与 a < b 一致）
void route_select_fast(const float* gate_logits, int32_t n_experts,
                       const float* bias, const RouteConfig& cfg,
                       RouteResult* out) {
    static thread_local std::vector<float> score;
    // dump 模式下走原实现，保证 DSV41_DUMP_MOE 的中间量照旧可导出
    static const bool keep_orig = (std::getenv("DSV41_DUMP_MOE") != nullptr);
    if (out == nullptr || n_experts <= 0 || cfg.n_used <= 0 || keep_orig ||
        cfg.n_used > 16) {
        if (out != nullptr) {
            *out = route_token(gate_logits, n_experts, bias, cfg);
        }
        return;
    }
    const int32_t n_used = std::min(cfg.n_used, n_experts);
    const float temp = (cfg.gate_temp > 0.0f) ? cfg.gate_temp : 1.0f;
    const float inv_temp = 1.0f / temp;

    score.resize(static_cast<size_t>(n_experts));
    for (int32_t i = 0; i < n_experts; ++i) {
        score[static_cast<size_t>(i)] =
            sqrtsoftplus(gate_logits[i] * inv_temp);
    }

    float best_v[17];
    int32_t best_i[17];
    int32_t m = 0;
    for (int32_t i = 0; i < n_experts; ++i) {
        const float v =
            score[static_cast<size_t>(i)] + (bias ? bias[i] : 0.0f);
        // 常态是「不如当前第 k 名」，一次比较就跳过
        if (m == n_used && !(v > best_v[n_used - 1])) continue;
        int32_t j = (m < n_used) ? m : n_used - 1;
        while (j > 0 && v > best_v[j - 1]) {
            best_v[j] = best_v[j - 1];
            best_i[j] = best_i[j - 1];
            --j;
        }
        best_v[j] = v;
        best_i[j] = i;
        if (m < n_used) ++m;
    }

    out->experts.resize(static_cast<size_t>(n_used));
    out->weights.resize(static_cast<size_t>(n_used));
    for (int32_t k = 0; k < n_used; ++k) {
        out->experts[static_cast<size_t>(k)] = best_i[k];
        out->weights[static_cast<size_t>(k)] =
            score[static_cast<size_t>(best_i[k])];
    }

    if (cfg.norm_topk && n_used > 1) {
        double sum = 0.0;
        for (float w : out->weights) sum += w;
        // 官方用 1e-20 而非 norm_eps（与训练一致）
        const float d = static_cast<float>(sum) + 1e-20f;
        if (d > 0.0f) {
            const float inv = 1.0f / d;
            for (float& w : out->weights) w *= inv;
        }
    }
    for (float& w : out->weights) w *= cfg.route_scale;
}

}  // namespace

// 投机预取用的路由历史（跨 token 保留）
struct ExpertHistory {
    static constexpr int32_t kMaxL = 64;
    static constexpr int32_t kMaxK = 8;
    int32_t prev[kMaxL][kMaxK];
    int32_t prev_n[kMaxL];
    int32_t cur[kMaxL][kMaxK];
    int32_t cur_n[kMaxL];
    int32_t last_layer = -1;
    int tok_done = 0;
    // 统计
    long long hit = 0;
    long long tot = 0;
    int layer_cnt = 0;
};
inline ExpertHistory& expert_history() {
    static ExpertHistory h{};
    return h;
}

bool moe_forward_token(const MoeWeights& w, const MoeParams& p,
                       const float* x, MoeWorkspace* ws, float* out,
                       std::string* error) {
    if (!w.valid() || !x || !ws || !out) {
        if (error) *error = "moe_forward_token 参数为空";
        return false;
    }

    ws->reserve(p);

    // ---- 1. gate: (dim -> n_experts) 得到 logits ----
    {
        auto rt0 = std::chrono::steady_clock::now();
        const bool ok = gate_matvec_route(w.gate_inp, x,
                                          ws->gate_logits.data(), &ws->row_buf);
        auto rt1 = std::chrono::steady_clock::now();
        block_profile().moe_route_ms +=
            std::chrono::duration<double, std::milli>(rt1 - rt0).count();
        if (!ok) {
            if (error) *error = "gate_inp matvec 失败";
            return false;
        }
    }

    // ---- 2. noaux_tc 路由 ----
    RouteConfig rc;
    rc.n_used = p.n_used;
    rc.route_scale = p.route_scale;
    rc.norm_topk = p.norm_topk;
    rc.gate_temp = p.gate_temp;

    RouteResult r;
    {
        auto rt0 = std::chrono::steady_clock::now();
        route_select_fast(ws->gate_logits.data(), p.n_experts, w.bias.data(),
                          rc, &r);
        auto rt1 = std::chrono::steady_clock::now();
        block_profile().moe_route_ms +=
            std::chrono::duration<double, std::milli>(rt1 - rt0).count();
    }
    if (static_cast<int32_t>(r.experts.size()) != p.n_used) {
        if (error) *error = "路由返回的专家数不符";
        return false;
    }

    // 单专家字节数（变长布局下逐层不同，用该层实际值）
    auto expert_bytes_of = [&](int32_t e) -> int64_t {
        if (ws->sharded != nullptr) {
            const int64_t b = ws->sharded->expert_bytes(ws->last_layer, e);
            if (b > 0) return b;
        }
        return 6912000;   // 层 0-19 的实测值，作为兜底
    };

    // ---- 2b. 六层调度 ----
    //
    // 有调度器时先问计划。计划本身不改数值结果，只是告知
    // 「这些专家现在在哪一层、要搬到哪个 unit」，
    // 搬运与计算仍由 ExpertStream 执行。
    //
    // 关键：调度失败不影响推理（plan 返回空计划，等同不做调度）。
    if (ws->sharded != nullptr) {
        ws->last_plan = ws->sharded->plan(
            ws->last_layer, r.experts.data(),
            static_cast<int32_t>(r.experts.size()), ws->step_seconds);
    } else {
        ws->last_plan = TokenPlan{};
    }

    // ---- 2b2. 记录专家热度 ----
    //
    // 用户要求「剩余显存填满专家，优先填充被换走概率小的」。
    // 这里累计每个 (layer, expert) 被路由到的次数，
    // 后面按热度降序填进常驻池。
    if (ws->heat != nullptr) {
        ws->heat->observe(ws->last_layer, r.experts.data(),
                          static_cast<int32_t>(r.experts.size()));
        // 记录本层触达的专家数，供「层内最适 m」使用。
        // 各层路由集中度不同，三区的 m 应该按层调整。
        ws->heat->note_layer_touched(ws->last_layer,
                                     static_cast<int32_t>(r.experts.size()));
    }

    // ---- 2c. 专家热缓存 ----
    //
    // 三件事：
    //   1. observe_routing：把本层路由喂给转移表，供下一层的预取学习
    //   2. lookup：已在显存的专家不必再搬（顺序会变，下面逐专家查）
    //   3. plan_prefetch：为下一层生成预取候选
    //
    // 缓存不可用（未启用/初始化失败）时全部跳过，行为与之前一致。
    if (ws->expert_cache != nullptr) {
        ws->expert_cache->observe_routing(ws->last_layer, r.experts);

        // 预取 **本层** 的下一 token 版本（同层跨 token 相关性强）。
        // 中间还有几十层的时间可以搬完。
        auto cands = ws->expert_cache->plan_prefetch(
            ws->last_layer, r.experts,
            /*available_bandwidth_bps=*/2LL * 1000 * 1000 * 1000,
            /*step_seconds=*/0.14);   // 单层实测约 140 ms
        ws->last_prefetch = std::move(cands);
    }

    // ---- 3. 逐专家累加 ----
    //
    // 有 expert_stream 时路由专家走 GPU（单专家 82.3ms -> 0.588ms），
    // 否则走 CPU。两条路径结果一致（GPU kernel 与 CPU 解码逐位对齐）。
    std::vector<float> y(static_cast<size_t>(p.dim), 0.0f);

    // ---- 投机预取的「预测准确率」统计（只统计，不搬数据）----
    //
    // predicted(L) = 上一 token 的 L 层
    //              ∪ 本 token 的 L-1 层
    //              ∪ 本 token 的 L-2 层
    //
    // 如果这个并集覆盖不了实际的 top-k，预取就是白搬 —— 必须先量出来。
    {
        constexpr int32_t kMaxL = ExpertHistory::kMaxL;
        constexpr int32_t kMaxK = ExpertHistory::kMaxK;
        auto& H = expert_history();
        auto& prev_tok = H.prev;
        auto& prev_n = H.prev_n;
        auto& cur_tok = H.cur;
        auto& cur_n = H.cur_n;
        auto& last_layer_seen = H.last_layer;
        auto& hit_sum = H.hit;
        auto& tot_sum = H.tot;
        auto& tok_done = H.tok_done;
        auto& layer_cnt = H.layer_cnt;

        const int32_t L = ws->last_layer < kMaxL ? ws->last_layer : kMaxL - 1;
        if (last_layer_seen >= 0 && L <= last_layer_seen) {
            // 层号回退 -> 新 token：本 token 的cur 变成下个 token 的 prev
            for (int32_t i = 0; i < kMaxL; ++i) {
                prev_n[i] = cur_n[i];
                for (int32_t j = 0; j < kMaxK; ++j) {
                    prev_tok[i][j] = cur_tok[i][j];
                }
            }
            ++tok_done;
        }
        last_layer_seen = L;

        const int32_t k = p.n_used < kMaxK ? p.n_used : kMaxK;
        for (int32_t j = 0; j < k; ++j) {
            cur_tok[L][j] = r.experts[static_cast<size_t>(j)];
        }
        cur_n[L] = k;

        if (tok_done > 0) {
            int32_t hit = 0;
            for (int32_t j = 0; j < k; ++j) {
                const int32_t e = r.experts[static_cast<size_t>(j)];
                bool found = false;
                for (int32_t m = 0; m < prev_n[L] && !found; ++m) {
                    if (prev_tok[L][m] == e) found = true;
                }
                for (int32_t d = 1; d <= 2 && !found; ++d) {
                    if (L - d < 0) { break; }
                    for (int32_t m = 0; m < cur_n[L - d] && !found; ++m) {
                        if (cur_tok[L - d][m] == e) found = true;
                    }
                }
                if (found) { ++hit; }
            }
            hit_sum += hit;
            tot_sum += k;
        }

        ++layer_cnt;
        if ((layer_cnt % 40) == 0 && tot_sum > 0) {
            const double rate = 100.0 * static_cast<double>(hit_sum) /
                                static_cast<double>(tot_sum);
            std::fprintf(stderr,
                         "[PREDICT] %d 层后：预测命中 %lld/%lld = %.1f%%"
                         "（换 token %d 次）\n",
                         layer_cnt, hit_sum, tot_sum, rate, tok_done);
            hit_sum = 0;
            tot_sum = 0;
        }
    }

    ExpertWeights ew;

    // 多卡：ws->expert_streams 非空时优先，按专家 ID 哈希分流。
    // 单卡：退回原来的 expert_stream。
    const int32_t n_streams = static_cast<int32_t>(ws->expert_streams.size());
    bool use_stream = false;
    if (n_streams > 0) {
        for (int32_t i = 0; i < n_streams; ++i) {
            if (ws->expert_streams[static_cast<size_t>(i)] != nullptr &&
                ws->expert_streams[static_cast<size_t>(i)]->ready()) {
                use_stream = true;
                break;
            }
        }
    }
    if (!use_stream) {
        use_stream =
            (ws->expert_stream != nullptr && ws->expert_stream->ready());
    }

    {
        static int dbg = 0;
        if (dbg < 2) {
            std::fprintf(stderr,
                         "[MOE] layer=%d n_streams=%d use_stream=%d es=%p ready=%d\n",
                         ws->last_layer, n_streams, (int)use_stream,
                         (void*)ws->expert_stream,
                         ws->expert_stream ? (int)ws->expert_stream->ready() : -1);
            for (int32_t si = 0; si < n_streams; ++si) {
                ExpertStream* sp = ws->expert_streams[(size_t)si];
                std::fprintf(stderr, "  stream[%d] ptr=%p ready=%d\n", si,
                             (void*)sp, sp ? (int)sp->ready() : -1);
            }
            ++dbg;
        }
    }

    // ---- 多卡并行：每卡一个线程，各自跑自己的专家子集 ----
    //
    // 为什么值得：单线程串行时，6 个专家一个算完再算下一个，
    // 每个都要 cudaSetDevice 切卡（实测双卡 1789 ms 反而慢于单卡 1605）。
    // 每卡一个线程后，线程固定绑一张卡，切卡降到 1 次，
    // 且两卡的专家真正同时算。
    //
    // 结果按 k 顺序累加，保证数值与串行一致。
    // DSV41_NO_MT=1 强制走单流批量路径（forward_batch），用于 A/B。
    // 双卡时 use_mt 为真，forward_batch 根本不会被调用。
    const bool no_mt = (std::getenv("DSV41_NO_MT") != nullptr);
    const bool use_mt =
        use_stream && n_streams > 1 && p.n_used > 1 && !no_mt;
    const auto _t_exp0 = std::chrono::steady_clock::now();
    if (use_mt) {
        struct LaneResult {
            std::vector<int32_t> eids;    // 本 lane 负责的专家 id
            std::vector<float> wws;       // 对应的路由权重
            std::vector<float> out;       // 累积输出，p.dim 个 float
            bool ok = true;
            std::string err;
        };
        // 第三个 lane = CPU。只有 DSV41_CPU_EXPERTS>0 且 CPU_THREADS>1 才启用。
        // 默认给 CPU 2 个专家（配合动态认领）。
        //
        // 历史教训：**静态**分配下 CPU lane 是负优化（1.30 -> 1.54 s，
        // 因为被钉成关键路径，route 37.9 -> 44~52 ms）。但改成动态认领后
        // 它只在真正有空时才拿活，同一个 CPU lane 就变成正收益了。
        //
        // 实测（同一构建、同一页面状态，--gen 12）：
        //     PULL_GPU=6  CPU 关           2.12 s   experts 1190
        //     PULL_GPU=2  CPU 关           1.73 s   experts  937
        //     PULL_GPU=1  CPU 关           1.46 s   experts  901
        //     PULL_GPU=2  CPU 领1/上限2    1.02 s   experts  592   <- 最好
        //
        // 所以默认：CPU 2 专家 / 8 线程 / 每次领 1 个，GPU 每次领 2 个。
        const int32_t kCpuExperts = [] {
            // 实测：默认 2 会让 CPU 抢走 3/6 个专家，两张卡只剩 2 和 1，
            // 其中一张大部分时间空闲（用户观察到 0% 占用）。
            // 1 个最优：gpu0=2 gpu1=2 cpu=1 -> 1.06 s（CPU 关是 1.52 s）。
            const char* v = std::getenv("DSV41_CPU_EXPERTS");
            return v != nullptr ? std::atoi(v) : 1;
        }();
        const int32_t kCpuThreads = [] {
            const char* v = std::getenv("DSV41_CPU_THREADS");
            return v != nullptr ? std::atoi(v) : 8;
        }();
        // 至少给 GPU 留 1 个专家
        const bool use_cpu_lane = (kCpuExperts > 0) && (kCpuThreads > 1) &&
                                  (kCpuExperts < p.n_used);
        // CPU lane 每个 processor group 一条（本机 72 逻辑核 = 2 个 group）
        // 目的：两个 socket 真正并行，且每个专家的行只在一个 socket 的池里算
        const int32_t n_cpu_lanes = [&] {
            if (!use_cpu_lane) return 0;
            const int32_t g = socket_topo().groups;
            return (g > 1) ? g : 1;
        }();
        const int32_t n_lanes = n_streams + n_cpu_lanes;
        // 给 GPU 的专家数（剩下的给 CPU lane）
        const int32_t n_gpu_used = p.n_used - (use_cpu_lane ? kCpuExperts : 0);

        std::vector<LaneResult> lanes(static_cast<size_t>(n_lanes));
        for (int32_t i = 0; i < n_lanes; ++i) {
            // 每 lane 只留一个「累积输出」，不再为每个专家留 dim 个 float
            lanes[static_cast<size_t>(i)].out.assign(
                static_cast<size_t>(p.dim), 0.0f);
        }

        // ---- 动态分工：共享任务队列 ----
        //
        // 原来是静态 owner[]：按 4:2 权重把专家固定分给各 lane，CPU 固定拿末尾 N 个。
        // 问题是某一层如果 GPU 那条 lane 慢，CPU 算完就空等；反之 CPU 那 2 个
        // 就成了关键路径（实测 1.30 -> 1.54 s，route 37.9 -> 44~52 ms）。
        //
        // 改成：所有 lane 从同一个原子计数器领任务，谁先回头谁多拿。
        //   GPU lane pull 大小 = DSV41_PULL_GPU（默认 1）
        //     实测「领得越少越快」，单调：
        //       n=1 1.07s/558ms   n=2 1.29s/722ms   n=3 1.45s/986ms   n=6 2.23s/1242ms
        //     原因：领一大批时一条 lane 把专家全抓走，**另一张卡全程空闲**，
        //     聚合带宽减半。领 1 个时两 lane 交替抢，两张卡同时在搬。
        //   （原注释：>=2 才有批量，如下）
        //     因为 forward_batch 是一次入队+层末一次同步，逐个算会退化）
        //   CPU lane pull 大小 = DSV41_PULL_CPU（默认 1，随时可退）
        std::atomic<int32_t> next_expert{0};

        // ---- 发起投机预取：预测 L+1 层 ----
        //
        // 此刻 L 层的专家刚开始进卡，拷贝引擎随后就进入空闲段（实测占空比
        // 65~81%），正好用来搬下一层。
        // 预测集 = 上一 token 的 L+1 层 u 本 token 的 L 层
        // （[PREDICT] 实测这个并集平均命中 65%）。
        {
            // 默认关：实测一开就崩（见下面的注释），先保留代码待查。
            // DSV41_PREFETCH=1 打开。
            static const bool kPf = [] {
                return std::getenv("DSV41_PREFETCH") != nullptr;
            }();
            auto& hh = expert_history();
            const int32_t Lp = ws->last_layer + 1;
            if (kPf && Lp < ExpertHistory::kMaxL) {
                int32_t pred[ExpertHistory::kMaxK * 2];
                int32_t np = 0;
                for (int32_t m = 0; m < hh.prev_n[Lp] &&
                                    np < ExpertHistory::kMaxK * 2; ++m) {
                    pred[np++] = hh.prev[Lp][m];
                }
                const int32_t Lc = ws->last_layer < ExpertHistory::kMaxL
                                       ? ws->last_layer
                                       : ExpertHistory::kMaxL - 1;
                for (int32_t m = 0; m < hh.cur_n[Lc] &&
                                    np < ExpertHistory::kMaxK * 2; ++m) {
                    pred[np++] = hh.cur[Lc][m];
                }
                if (np > 0) {
                    for (int32_t si = 0; si < n_streams; ++si) {
                        ExpertStream* e2 = ws->expert_streams[(size_t)si];
                        if (e2 == nullptr || !e2->ready()) {
                            continue;
                        }
                        ExpertResidentPool* pool = e2->resident_pool();
                        if (pool == nullptr) {
                            continue;
                        }
                        // 直接调池的 prefetch_async：池自己管流/事件/锁，
                        // 只用空闲槽、绝不驱逐。键用 L+1（这些专家给下一层）。
                        const QuantWeight* W[3] = {&w.gate_exps, &w.up_exps,
                                                   &w.down_exps};
                        for (int32_t t2 = 0; t2 < 3; ++t2) {
                            const int64_t rpe = W[t2]->n_out / 384;
                            const int64_t bytes = rpe * W[t2]->row_bytes();
                            if (rpe <= 0 || bytes <= 0) {
                                continue;
                            }
                            for (int32_t m2 = 0; m2 < np; ++m2) {
                                const int32_t eid = pred[m2];
                                if (eid < 0 || eid >= 384) {
                                    continue;
                                }
                                const uint8_t* src =
                                    W[t2]->data + static_cast<int64_t>(eid) * bytes;
                                pool->prefetch_async(ws->last_layer + 1, eid, t2,
                                                     src, bytes);
                            }
                        }
                    }
                }
            }
        }
        const int32_t kPullGpu = [] {
            const char* v = std::getenv("DSV41_PULL_GPU");
            const int32_t n = v != nullptr ? std::atoi(v) : 1;
            return n > 0 ? n : 1;
        }();
        const int32_t kPullCpu = [] {
            const char* v = std::getenv("DSV41_PULL_CPU");
            const int32_t n = v != nullptr ? std::atoi(v) : 1;
            return n > 0 ? n : 1;
        }();
        // CPU lane 最多能拿多少（0 = 只能由 GPU 算）
        const int32_t kCpuCap = use_cpu_lane ? kCpuExperts : 0;
        std::atomic<int32_t> cpu_taken{0};
        // 每条 lane 本层领到几个专家（诊断「某张卡 0 占用」用）
        static std::atomic<int32_t> lane_taken[8];
        // 累计：每条 lane 的忙时（微秒）与专家数，跨 token 统计
        static std::atomic<int64_t> lane_busy_us[8];
        static std::atomic<int64_t> lane_experts[8];
        static std::atomic<int64_t> wall_us_all{0};
        static std::atomic<int> layers_all{0};

        if (use_cpu_lane) {
            static int dbg_cpu = 0;
            if (dbg_cpu < 3) {
                std::fprintf(stderr,
                             "[CPULANE] 启用：GPU 分 %d 个专家，CPU 分 %d 个"
                             "（%d 线程）\n",
                             n_gpu_used, kCpuExperts, kCpuThreads);
                ++dbg_cpu;
            }
        }

        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_lanes));

        for (int32_t i = 0; i < n_streams; ++i) {
            ExpertStream* es =
                ws->expert_streams[static_cast<size_t>(i)];
            if (es == nullptr || !es->ready()) {
                lanes[static_cast<size_t>(i)].ok = false;
                lanes[static_cast<size_t>(i)].err = "lane 的 ExpertStream 未就绪";
                continue;
            }
            ths.emplace_back([&, i, es, kPullGpu]() {
                auto& lane = lanes[static_cast<size_t>(i)];
                es->set_layer(ws->last_layer);
                std::string e;
                lane.eids.clear();
                lane.wws.clear();
                // ★ pull 循环：每轮领 kPullGpu 个专家，一次 forward_batch
                //   - 入队到该 lane 自己的流，每轮只同步一次
                //   - 内部做双缓冲预取，H2D 与计算重叠
                //   - 内部按路由权重累加到 lane.out
                bool bret = true;
                while (true) {
                    lane.eids.clear();
                    lane.wws.clear();
                    while (static_cast<int32_t>(lane.eids.size()) < kPullGpu) {
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) break;
                        lane.eids.push_back(r.experts[static_cast<size_t>(k)]);
                        lane.wws.push_back(r.weights[static_cast<size_t>(k)]);
                    }
                    if (lane.eids.empty()) break;
                    lane_taken[i].fetch_add(
                        static_cast<int32_t>(lane.eids.size()),
                        std::memory_order_relaxed);
                    const auto _fb0 = std::chrono::steady_clock::now();
                    bret = es->forward_batch(
                        w.gate_exps, w.up_exps, w.down_exps,
                        lane.eids.data(), lane.wws.data(),
                        static_cast<int32_t>(lane.eids.size()), x,
                        lane.out.data(), p.dim, p.inter_dim,
                        p.swiglu_limit, 384, &e);
                    lane_busy_us[i].fetch_add(
                        static_cast<int64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - _fb0).count()),
                        std::memory_order_relaxed);
                    lane_experts[i].fetch_add(
                        static_cast<int64_t>(lane.eids.size()),
                        std::memory_order_relaxed);
                    if (!bret) break;
                }
                {
                    static int dbg = 0;
                    if (dbg < 8) {
                        std::fprintf(stderr,
                                     "[LANE] i=%d dev=%d n=%d ret=%d err=%s\n",
                                     i, es->device(),
                                     static_cast<int>(lane.eids.size()),
                                     static_cast<int>(bret),
                                     e.empty() ? "(空)" : e.c_str());
                        ++dbg;
                    }
                }
                if (!bret) {
                    lane.ok = false;
                    lane.err = e;
                }
            });
        }
        // ---- CPU lane ----
        //
        // 与两个 GPU lane 并行：它们各跑 forward_batch（走 PCIe），
        // CPU lane 从**统一的内存池**里读权重算自己的专家，完全不占 PCIe。
        // 用 cpu_expert_mt（自带 hg/hu 缓冲）而不是 expert_forward ——
        // 后者要用共享的 MoeWorkspace（gate_out/up_out/act/stream_scratch），
        // 多线程会竞态。
        for (int32_t ci = 0; ci < n_cpu_lanes; ++ci) {
            ths.emplace_back([&, kCpuThreads, ci]() {
                // 每条 CPU lane 固定一个 processor group（ci），
                // 该 lane 领到的专家的所有行都在这个 socket 的池里算
                auto& lane = lanes[static_cast<size_t>(n_streams + ci)];
                const int32_t gi_cpu = ci;
                ExpertWeights ew;
                std::vector<float> tmp(static_cast<size_t>(p.dim), 0.0f);
                // 先把线程池建好，别让第一个专家替所有层付建线程的钱
                CpuLanePool::instance(gi_cpu).warm(kCpuThreads);
                const auto _tc0 = std::chrono::steady_clock::now();
                int32_t cpu_batches = 0;
                // pull 循环：一次领 kPullCpu 个，受 kCpuCap 限制
                for (;;) {
                    lane.eids.clear();
                    lane.wws.clear();
                    while (static_cast<int32_t>(lane.eids.size()) < kPullCpu) {
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) break;
                        // 先占一个名额再判断：占到了才自增，占不到就不动计数器
                        // （原来的 fetch_add 先自增再比较，计数器比实际多 1）
                        int32_t cur = cpu_taken.load(std::memory_order_relaxed);
                        bool got = false;
                        while (cur < kCpuCap) {
                            if (cpu_taken.compare_exchange_weak(
                                    cur, cur + 1, std::memory_order_relaxed)) {
                                got = true;
                                break;
                            }
                        }
                        if (!got) break;
                        lane.eids.push_back(r.experts[static_cast<size_t>(k)]);
                        lane.wws.push_back(r.weights[static_cast<size_t>(k)]);
                    }
                    if (lane.eids.empty()) break;
                    cpu_batches += 1;
                for (size_t j = 0; j < lane.eids.size(); ++j) {
                    if (!slice_expert(w, lane.eids[j], &ew)) {
                        lane.ok = false;
                        lane.err = "slice_expert 失败";
                        return;
                    }
                    if (!cpu_expert_mt(ew, p, x, tmp.data(), kCpuThreads, gi_cpu)) {
                        lane.ok = false;
                        lane.err = "cpu_expert_mt 失败";
                        return;
                    }
                    axpy_f32(lane.out.data(), tmp.data(), lane.wws[j], p.dim);
                }
                }
                const double _ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _tc0).count();
                {
                    static std::atomic<int> _n{0};
                    const int k = _n.fetch_add(1);
                    if (k < 6) {
                        std::fprintf(stderr,
                                     "[CPULANE] layer=%d 专家=%zu 线程=%d "
                                     "自身耗时 %.2f ms，领了 %d 批\n",
                                     ws->last_layer,
                                     static_cast<size_t>(kPullCpu), kCpuThreads,
                                     _ms, cpu_batches);
                    }
                }
            });
        }

        for (auto& t : ths) {
            if (t.joinable()) t.join();
        }

        {
            const int nl = layers_all.fetch_add(1) + 1;
            wall_us_all.fetch_add(static_cast<int64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - _t_exp0).count()),
                std::memory_order_relaxed);
            if ((nl % 40) == 0) {
                const double wall = static_cast<double>(
                    wall_us_all.load(std::memory_order_relaxed)) / 1000.0;
                std::fprintf(stderr,
                             "[LANECUM] %d 层 墙钟 %.0f ms |", nl, wall);
                for (int32_t i = 0; i < n_streams; ++i) {
                    const double busy =
                        static_cast<double>(lane_busy_us[i].load(
                            std::memory_order_relaxed)) / 1000.0;
                    const int64_t ne = lane_experts[i].load(
                        std::memory_order_relaxed);
                    std::fprintf(stderr, " gpu%d: 忙 %.0f ms(%.0f%%) %lld 专家",
                                 i, busy, wall > 0 ? 100.0 * busy / wall : 0.0,
                                 static_cast<long long>(ne));
                }
                std::fprintf(stderr, "\n");
            }
        }

        bool all_ok = true;
        for (int32_t i = 0; i < n_lanes; ++i) {
            if (!lanes[static_cast<size_t>(i)].ok) {
                all_ok = false;
                if (error &&
                    error->empty()) {
                    *error = lanes[static_cast<size_t>(i)].err;
                }
            }
        }
        if (!all_ok) return false;

        // 各 lane 的部分和相加（权重已在 forward_batch 内部乘好）。
        // 注意：累加顺序与原来的「按 k 顺序」不同，float 舍入会变。
        for (int32_t i = 0; i < n_lanes; ++i) {
            axpy_f32(y.data(), lanes[static_cast<size_t>(i)].out.data(),
                     1.0f, p.dim);
        }
    } else {

    // ---- 批量快速路径 ----
    //
    // 单卡 + 有 ExpertStream 时，把本层 6 个专家一次性入队到同一条流，
    // 只在层末同步一次。
    //
    // 原来是逐个 forward：每个专家 4 次 cudaStreamSynchronize，
    // 240 专家/token = 960 次同步；而且 gate/up 结果要 D2H 回 CPU 做
    // swiglu 再 H2D 回去，每次累积还要多一次 D2H。
    // forward_batch 把 swiglu 和加权累加都放到 GPU，同步降到 40 次/token。
    //
    // 任何一步不满足（类型不是 IQ1_S/IQ2_XXS、显存不足等）都返回 false，
    // 下面回退到逐个循环。
    //
    // ★ 2026-11-18 修：原来这里还有个 ws->resident_pool == nullptr 条件。
    // 它是过时的 —— forward_batch 早就能查常驻池了（每个张量先 ensure_resident，
    // 命中就跳过 H2D）。结果常驻池一挂上，批量快速路径就被整个跳过，
    // 回退到「每专家 4 次流同步」的老循环（960 次同步/token）。
    // 实测 moe_experts 670 ms 里绝大部分就是这个 —— H2D 消融实验证明
    // 关掉 H2D 几乎不提速（1.29 vs 1.30 s/token），说明瓶颈是同步而不是搬运。
    bool batch_done = false;
    if (use_stream && n_streams == 0 && ws->expert_stream != nullptr &&
        p.n_used > 0) {
        ws->expert_stream->set_layer(ws->last_layer);
        batch_done = ws->expert_stream->forward_batch(
            w.gate_exps, w.up_exps, w.down_exps, r.experts.data(),
            r.weights.data(), p.n_used, x, y.data(), p.dim, p.inter_dim,
            p.swiglu_limit, 384, error);
        // 批量路径失败时静默回退到下面的逐个循环（错误已清空）。
        // 2026-11-18：注意 use_mt 为真时整段串行路径都不会执行，
        // 所以这里的批量路径只在单流（n_streams==0 且 use_mt 为假）时生效。
        if (!batch_done && error != nullptr) error->clear();
    }

    if (!batch_done)
    for (int32_t k = 0; k < p.n_used; ++k) {
        const int32_t eid = r.experts[static_cast<size_t>(k)];
        const float ww = r.weights[static_cast<size_t>(k)];

        // 从调度计划里查该专家应落到哪个 unit。
        //
        // 计划的 critical 列表里每个任务对应一个专家；若本专家不在
        // 计划里（已常驻 L1），to_unit 保持 -1 表示不需要搬运约束。
        // 优先问热缓存：命中就直接用它在的 unit，未命中则挑负载最轻的
        int32_t to_unit = -1;
        if (ws->expert_cache != nullptr) {
            to_unit = ws->expert_cache->lookup(ws->last_layer, eid);
            if (to_unit < 0) {
                // 未命中：搬运后插入缓存，unit 由负载均衡决定
                to_unit = ws->expert_cache->insert(ws->last_layer, eid,
                                                   expert_bytes_of(eid));
            }
        } else if (ws->sharded != nullptr) {
            to_unit = ws->sharded->unit_of(ws->last_layer, eid);
        }

        bool ok = false;
        if (use_stream) {
            // 选流：按 (layer, expert) 做乘法哈希，保证同一专家每次都落到同一张卡
            // （常驻池按卡建索引，绑定必须稳定）。
            ExpertStream* es = ws->expert_stream;
            if (n_streams > 0) {
                // 按「层内序号 k」交替分卡，不用哈希。
                //
                // 哈希会让同一层的 6 个专家几乎必然分散到两卡，
                // 每个专家都要 cudaSetDevice 切上下文，
                // 实测双卡比单卡还慢（卡0 大量空等）。
                //
                // 用 k 交替后，切卡次数固定为 n_used 次（6），
                // 且相邻的两次必然在切，绕开了 set_device_cached 的快路径，
                // 但至少次数可预期。
                //
                // 更好的做法是「先把同一张卡的专家跑完再换卡」，
                // 但专家结果要按 k 顺序累加，改动较大，先保证正确性。
                const size_t idx =
                    static_cast<size_t>(k) % static_cast<size_t>(n_streams);
                ExpertStream* cand = ws->expert_streams[idx];
                if (cand != nullptr && cand->ready()) {
                    es = cand;
                } else {
                    for (int32_t i = 0; i < n_streams; ++i) {
                        if (ws->expert_streams[static_cast<size_t>(i)] != nullptr &&
                            ws->expert_streams[static_cast<size_t>(i)]->ready()) {
                            es = ws->expert_streams[static_cast<size_t>(i)];
                            break;
                        }
                    }
                }
            }
            if (es == nullptr) {
                if (error) *error = "没有可用的 ExpertStream";
                return false;
            }
            // 常驻池按 (layer, expert, tag) 索引，每次都要告诉它本层号
            es->set_layer(ws->last_layer);
            // 传整张量视图 + 专家号，由 ExpertStream 负责切片与搬运
            ok = es->forward(
                w.gate_exps, w.up_exps, w.down_exps, eid, x,
                ws->down_out.data(), p.dim, p.inter_dim, p.swiglu_limit,
                384, error, to_unit);
        } else {
            if (!slice_expert(w, eid, &ew, error)) return false;
            ok = expert_forward(ew, p, x, ws, ws->down_out.data(), error);
        }
        if (!ok) return false;

        // 向量化累加（AVX2 一次 8 个 float）
        axpy_f32(y.data(), ws->down_out.data(), ww, p.dim);
    }
    }   // end else (串行路径)

    // 专家耗时统一计入 moe_experts_ms（并行和串行都走这里）
    block_profile().moe_experts_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - _t_exp0).count();

    // ---- 4. 共享专家（每 token 必过，不乘路由权重）----
    {
        auto st0 = std::chrono::steady_clock::now();
        const bool ok = expert_forward(w.shared, p, x, ws, ws->down_out.data(),
                                       error);
        auto st1 = std::chrono::steady_clock::now();
        const double sd = std::chrono::duration<double, std::milli>(st1 - st0).count();
        block_profile().moe_shared_ms += sd;
        {
            static double s_sum = 0, s_max = 0;
            static int s_cnt = 0;
            s_sum += sd;
            if (sd > s_max) s_max = sd;
            if (sd > 50.0) {
                std::fprintf(stderr,
                             "[SH-SLOW] layer=%d %.1f ms ptr=%p/%p/%p\n",
                             ws->last_layer, sd,
                             w.shared.gate.gpu ? w.shared.gate.gpu->device_ptr : nullptr,
                             w.shared.up.gpu ? w.shared.up.gpu->device_ptr : nullptr,
                             w.shared.down.gpu ? w.shared.down.gpu->device_ptr : nullptr);
            }
            if (++s_cnt == 40) {
                std::fprintf(stderr,
                             "[SH] 40 层: 合计 %.1f ms, 平均 %.2f ms, 最大 %.2f ms\n",
                             s_sum, s_sum / 40.0, s_max);
                s_sum = 0;
                s_max = 0;
                s_cnt = 0;
            }
        }
        if (!ok) return false;
    }
    add_f32(y.data(), ws->down_out.data(), p.dim);

    std::memcpy(out, y.data(), static_cast<size_t>(p.dim) * sizeof(float));

    // 三区方案：本层算完，释放「计算区」的专家槽位，
    // 腾出来给下一层的专家和预取。热区（zone 0）不受影响。
    if (ws->resident_pool != nullptr) {
        ws->resident_pool->release_compute_zone();
    }
    return true;
}

}  // namespace dsv41