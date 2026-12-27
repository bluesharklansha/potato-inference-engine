// ============================================================================
// moe_forward.cpp
// ============================================================================
#include "cpu_stream.hpp"
#include "moe_union.hpp"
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
    if (e.gate.gpu && e.up.gpu && e.down.gpu && !ws->force_cpu) {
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

/// gate_inp 的单行点积（BF16 权重）。
///
/// 算术必须与 linear.cpp matvec_quant 的 BF16 直通分支完全一致：
/// cvtepu16_epi32 + slli32(16) 在寄存器里转 f32，2 路累加器、i 每次 +16、
/// acc0+acc1 → lo+hi → hadd → hadd，标量尾巴 (u16<<16) 转 float 再乘加。
inline float gate_dot_bf16(const uint16_t* DSV41_RESTRICT row,
                           const float* DSV41_RESTRICT x, int32_t n) {
    int32_t i = 0;
    float acc = 0.0f;
#ifdef DSV41_HAVE_AVX2
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m256i h0 = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
            const __m256i h1 = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8)));
            const __m256 r0 = _mm256_castsi256_ps(_mm256_slli_epi32(h0, 16));
            const __m256 r1 = _mm256_castsi256_ps(_mm256_slli_epi32(h1, 16));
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
    for (; i < n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(row[i]) << 16;
        float r = 0.0f;
        std::memcpy(&r, &bits, sizeof(r));
        acc += r * x[i];
    }
    return acc;
}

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

/// gate_inp 常驻副本（F32 type 0 / BF16 type 30）。
///
/// 拷的是**完全相同的字节**，而且之后 matvec 读的仍然是同样的地址布局，
/// 所以 384 个 logits 逐位不变。BF16 按 2 字节/元素拷（GSQ 的 gate_inp
/// 是 384x5120 BF16，40 层 157 MB/token；拷进常驻缓冲避免被页缓存顶掉）。
const uint8_t* gate_inp_resident(const QuantWeight& w) {
    const size_t n =
        static_cast<size_t>(w.n_in) * static_cast<size_t>(w.n_out);
    const size_t elem = (w.type_id == 30) ? size_t{2} : size_t{4};
    // 小张量不值得搬（单测里常见 384x5120 以下的自造权重）
    if (!route_pin_enabled() || (w.type_id != 0 && w.type_id != 30) ||
        n < (size_t{1} << 18)) {
        return nullptr;
    }
    struct Slot {
        const void* src = nullptr;
        std::vector<uint8_t> buf;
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
    s.buf.resize(n * elem);
    std::memcpy(s.buf.data(), w.data, n * elem);
    s.src = static_cast<const void*>(w.data);
    ++used;
    bytes += static_cast<int64_t>(n * elem);
    if (used <= 3 || used % 10 == 0) {
        std::fprintf(stderr,
                     "[ROUTE] gate_inp 常驻副本：%d 层，累计 %.1f MB\n", used,
                     static_cast<double>(bytes) / 1e6);
    }
    return s.buf.data();
}

/// gate_inp 的 matvec（并行，逐位一致）。
///
/// F32（type 0）与 BF16（type 30）走这里，其它类型/形状一律回
/// matvec_quant。首次调用（按类型各一次）会与 matvec_quant 做一次
/// 逐位自检：万一日后 linear.cpp 的算术被改动，这里会静默退回串行，
/// 而不是悄悄改掉模型输出。
bool gate_matvec_route(const QuantWeight& w, const float* x, float* y,
                       std::vector<float>* scratch) {
    const bool is_bf16 = (w.type_id == 30);
    const bool is_f32 = (w.type_id == 0);
    if (!route_mt_enabled() || (!is_f32 && !is_bf16) || w.n_in <= 0 ||
        w.n_out <= 0 || (w.n_in & 15) != 0) {
        return matvec_quant(w, x, y, scratch);
    }
    RoutePool& pool = route_pool();
    const int nt = pool.size();
    const int32_t n_in = static_cast<int32_t>(w.n_in);
    const int32_t n_out = static_cast<int32_t>(w.n_out);
    if (nt <= 1 || n_out < nt) return matvec_quant(w, x, y, scratch);

    static int mode_f32 = 0;    // -1 串行 / 0 未定 / 1 并行
    static int mode_bf16 = 0;
    int& mode = is_bf16 ? mode_bf16 : mode_f32;
    if (mode < 0) return matvec_quant(w, x, y, scratch);

    const int32_t per = (n_out + nt - 1) / nt;
    const uint8_t* base = w.data;
    if (const uint8_t* res = gate_inp_resident(w)) base = res;
    if (is_bf16) {
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(base);
        pool.run([&](int t) {
            const int32_t o0 = static_cast<int32_t>(t) * per;
            const int32_t o1 = std::min<int32_t>(n_out, o0 + per);
            const uint16_t* row = b16 + static_cast<int64_t>(o0) * n_in;
            for (int32_t o = o0; o < o1; ++o, row += n_in) {
                y[o] = gate_dot_bf16(row, x, n_in);
            }
        });
    } else {
        const float* f32 = reinterpret_cast<const float*>(base);
        pool.run([&](int t) {
            const int32_t o0 = static_cast<int32_t>(t) * per;
            const int32_t o1 = std::min<int32_t>(n_out, o0 + per);
            const float* row = f32 + static_cast<int64_t>(o0) * n_in;
            for (int32_t o = o0; o < o1; ++o, row += n_in) {
                y[o] = gate_dot_f32(row, x, n_in);
            }
        });
    }
    if (mode == 1) return true;

    std::vector<float> ref(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> sc;
    const bool same =
        matvec_quant(w, x, ref.data(), &sc) &&
        std::memcmp(ref.data(), y, sizeof(float) * static_cast<size_t>(n_out)) == 0;
    mode = same ? 1 : -1;
    std::fprintf(stderr, "[ROUTE] 并行 gate matvec 自检（type=%s）：%s（%d 线程）\n",
                 is_bf16 ? "BF16" : "F32", same ? "逐位一致" : "不一致，退回串行", nt);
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


// ---------------------------------------------------------------------------
// S2：一批 token 的 MoE，按专家并集派任务
// ---------------------------------------------------------------------------
bool moe_forward_batch(const MoeWeights& w, const MoeParams& p,
                       const float* x_all, int32_t x_stride, int32_t n_tok,
                       MoeWorkspace* ws, float* out_all, int32_t out_stride,
                       std::string* error, bool include_shared) {
    if (!w.valid() || x_all == nullptr || ws == nullptr ||
        out_all == nullptr || n_tok <= 0) {
        if (error) *error = "moe_forward_batch 参数为空";
        return false;
    }
    if (x_stride < p.dim || out_stride < p.dim) {
        if (error) *error = "moe_forward_batch 步长小于 dim";
        return false;
    }
    // 可用流：只取 ready 的那些
    std::vector<ExpertStream*> streams;
    for (auto* s : ws->expert_streams) {
        if (s != nullptr && s->ready()) streams.push_back(s);
    }
    if (streams.empty()) {
        if (error) *error = "moe_forward_batch 无可用 ExpertStream";
        return false;
    }
    ws->reserve(p);

    // ---- 1. 逐 token 路由 ----
    RouteConfig rc;
    rc.n_used = p.n_used;
    rc.route_scale = p.route_scale;
    rc.norm_topk = p.norm_topk;
    rc.gate_temp = p.gate_temp;

    const int32_t k = p.n_used;
    std::vector<int32_t> picks(static_cast<size_t>(n_tok) * k, 0);
    std::vector<float> pickw(static_cast<size_t>(n_tok) * k, 0.0f);
    for (int32_t tk = 0; tk < n_tok; ++tk) {
        const float* xt = x_all + static_cast<int64_t>(tk) * x_stride;
        {
            auto rt0 = std::chrono::steady_clock::now();
            const bool ok2 = gate_matvec_route(w.gate_inp, xt,
                                              ws->gate_logits.data(),
                                              &ws->row_buf);
            block_profile().moe_route_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - rt0).count();
            if (!ok2) {
                if (error) *error = "batch: gate_inp matvec 失败";
                return false;
            }
        }
        RouteResult r;
        route_select_fast(ws->gate_logits.data(), p.n_experts, w.bias.data(),
                          rc, &r);
        if (static_cast<int32_t>(r.experts.size()) != k) {
            if (error) *error = "batch: 路由专家数不符";
            return false;
        }
        for (int32_t j = 0; j < k; ++j) {
            picks[static_cast<size_t>(tk) * k + j] = r.experts[static_cast<size_t>(j)];
            pickw[static_cast<size_t>(tk) * k + j] = r.weights[static_cast<size_t>(j)];
        }
        if (ws->heat != nullptr) {
            ws->heat->observe(ws->last_layer, r.experts.data(), k);
            ws->heat->note_layer_touched(ws->last_layer, k);
        }
    }

    // ---- 2. 专家并集 ----
    int32_t dropped = 0;
    UnionPlan plan = build_union_plan(picks.data(), pickw.data(), n_tok, k,
                                      p.n_experts, &dropped);
    if (plan.n_tasks() == 0) {
        if (error) *error = "batch: 并集为空";
        return false;
    }

    // ---- 3. x 上传 / out 清零（设备缓冲，静态复用）----
    //
    // 必须先切到「流所在的那张卡」再分配。
    // 否则 cudaMalloc 落在当前设备、cudaMemsetAsync 却用另一张卡的流 ->
    // 跨设备 -> illegal memory access，而且是在 forward_multi_x **之前**发生，
    // 把上下文污染掉（实测症状：先报 zero_f32 illegal access，再报 MoE 的 H2D 失败）。
    if (cudaSetDevice(streams[0]->device()) != cudaSuccess) {
        if (error) *error = "moe_forward_batch: cudaSetDevice 失败";
        return false;
    }
    const int32_t dim = p.dim;
    const size_t need_x = static_cast<size_t>(n_tok) * dim;

    // ---- 设备缓冲：**每张卡一套** ----
    //
    // 原来只有一套 static d_x/d_out，在首次调用时的设备上分配。
    // 一旦把任务分派到另一张卡的流上，那块缓冲就在错误的设备上 ->
    // 跨设备拷贝/内核 -> 报 "ResidentPool: H2D 失败"。
    // 这就是之前"按专家选卡"在第 0 层就失败的真因，不是池的问题。
    struct DevBuf {
        float* x = nullptr;
        float* out = nullptr;
        size_t cap = 0;
        int32_t dev = -1;
    };
    static std::vector<DevBuf> devbufs;
    if (devbufs.size() < streams.size()) devbufs.resize(streams.size());

    for (size_t si = 0; si < streams.size(); ++si) {
        const int32_t dev = streams[si]->device();
        DevBuf& b = devbufs[si];
        if (cudaSetDevice(dev) != cudaSuccess) {
            if (error) *error = "batch: cudaSetDevice 失败";
            return false;
        }
        if (b.cap < need_x || b.dev != dev) {
            if (b.x != nullptr) (void)cudaFree(b.x);
            if (b.out != nullptr) (void)cudaFree(b.out);
            b.x = nullptr; b.out = nullptr; b.cap = 0; b.dev = dev;
            if (cudaMalloc(&b.x, need_x * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&b.out, need_x * sizeof(float)) != cudaSuccess) {
                if (b.x != nullptr) { (void)cudaFree(b.x); b.x = nullptr; }
                if (b.out != nullptr) { (void)cudaFree(b.out); b.out = nullptr; }
                if (error) *error = "batch: 设备缓冲分配失败";
                return false;
            }
            b.cap = need_x;
        }
        // 每张用到的卡各上传一份 x（n_tok x dim x 4B，很小），并清零它的 out
        for (int32_t tk = 0; tk < n_tok; ++tk) {
            if (cudaMemcpyAsync(b.x + static_cast<int64_t>(tk) * dim,
                                x_all + static_cast<int64_t>(tk) * x_stride,
                                static_cast<size_t>(dim) * sizeof(float),
                                cudaMemcpyHostToDevice,
                                matvec_stream()) != cudaSuccess) {
                if (error) *error = "batch: x 上传失败";
                return false;
            }
        }
        if (cudaMemsetAsync(b.out, 0, need_x * sizeof(float),
                            matvec_stream()) != cudaSuccess) {
            if (error) *error = "batch: out 清零失败";
            return false;
        }
    }

    // ---- 4. 逐任务：一个专家 × 它名下的一批 token ----
    const auto _t_exp0 = std::chrono::steady_clock::now();
    // S2 快速路径默认关。
    //
    // 现状：forward_multi_x 在真实 pipeline 里会触发非法内存访问
    // （表面报 ResidentPool: H2D 失败，随后整个上下文被污染，连回退路径的
    //  zero_f32 都报 illegal memory access）。池存在、设备一致性检查通过、
    // 字节数 2.90 MiB < 槽 4 MiB，根因未定位。
    //
    // 所以默认走「逐 token 回退」—— 数值与单 token 路径完全一致，
    // 只是没有并集收益。查清后再用 DSV41_ENABLE_S2=1 打开。
    // **默认关**（必须）。
    //
    // 打开后实测要么触发 illegal memory access、要么直接卡住（GPU 0%、36°C，
    // 300 秒不结束），根因未定位。DSV41_ENABLE_S2=1 可开（仅用于调试）。
    static const bool kEnableS2 = [] {
        const char* v = std::getenv("DSV41_ENABLE_S2");
        return v != nullptr && v[0] != '0' && v[0] != 0;
    }();
    std::string mxfail;
    if (!kEnableS2) {
        mxfail = "S2 默认关闭（DSV41_ENABLE_S2=1 可开）";
    }
    // 并集循环的进度点（DSV41_PF_TRACE=1）。
    // 不开这个的话，卡在 forward_multi_x 里时日志一片空白，
    // 分不清是第几个任务、哪个专家、几个 token。
    static const bool kTrace = std::getenv("DSV41_PF_TRACE") != nullptr;
    static const bool kMicro = std::getenv("DSV41_UNION_MICRO") != nullptr;
    static const bool kMicroAll = std::getenv("DSV41_UNION_MICRO_ALL") != nullptr;
    static const bool kAbOrder = std::getenv("DSV41_AB_ORDER") != nullptr;
    // 精确累加结果，供「下载之后」的比较使用
    static std::vector<float> g_acc_sum;
    if (kEnableS2 && kTrace) {
        std::fprintf(stderr,
                     "[PF] union 开始 layer=%d tasks=%d n_tok=%d streams=%zu\n",
                     ws->last_layer, plan.n_tasks(), n_tok, streams.size());
        std::fflush(stderr);
    }
    // ---- CPU lane：把并集里最后几个专家交给 CPU ----
    //
    // 依据：decode 每层只有 6 个专家，CPU 抢 1 个就变关键路径（实测不开
    // CPU 是 1.52 s、开是 1.06 s，但那是 6 个专家时的账）。
    // prefill 一层并集有几十个专家，两张卡跑不完，CPU 分担一两个不拖慢。
    // 这是「decode 的 lane 思路搬到 prefill」：任务队列按专家分，谁空谁领。
    //
    // 只做**确定性划分**（GPU 拿前面、CPU 拿最后 kCpuExperts 个），
    // 不用原子队列 —— prefill 的并集顺序在 plan 里已经定了，
    // 划分确定才能保证同输入同输出。
    const int32_t kCpuExpertsB = [] {
        const char* v = std::getenv("DSV41_CPU_EXPERTS");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    const int32_t kCpuThreadsB = [] {
        const char* v = std::getenv("DSV41_CPU_THREADS");
        return v != nullptr ? std::atoi(v) : 8;
    }();
    int32_t n_cpu_tasks = 0;
    if (kEnableS2 && kCpuExpertsB > 0 && kCpuThreadsB > 1) {
        n_cpu_tasks = std::min<int32_t>(kCpuExpertsB, plan.n_tasks() - 1);
        if (n_cpu_tasks < 0) n_cpu_tasks = 0;
    }
    const int32_t n_gpu_tasks = plan.n_tasks() - n_cpu_tasks;
    if (kTrace && n_cpu_tasks > 0) {
        std::fprintf(stderr, "[PF] union 分工：GPU %d 个任务，CPU %d 个任务（%d 线程）\n",
                     n_gpu_tasks, n_cpu_tasks, kCpuThreadsB);
        std::fflush(stderr);
    }



    // ---- 按「被多少 token 命中」降序排任务：命中多的优先给 GPU ----
    //
    // 理由（用户方案）：专家一旦进了显存，算 N 次不再增加 PCIe 流量；
    // 而搬运是带宽密集的。所以「搬一次、算 N 次」的收益随命中次数线性放大，
    // 命中次数最多的任务应该优先占用 GPU lane，把低命中率的丢给 CPU
    // （CPU 算得慢，但不需要搬权重）。
    //
    // prefill 时一个专家常被多个 token 同时命中；将来做多请求批处理时，
    // 跨请求的命中会让这个差距更大，所以按 n_tokens 排序是通用的。
    std::vector<int32_t> order(static_cast<size_t>(plan.n_tasks()));
    for (int32_t i = 0; i < plan.n_tasks(); ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return plan.tasks[static_cast<size_t>(a)].n_tokens() >
               plan.tasks[static_cast<size_t>(b)].n_tokens();
    });
    if (kTrace && plan.n_tasks() > 0) {
        int32_t n_multi = 0, sum_tok = 0;
        for (int32_t i = 0; i < plan.n_tasks(); ++i) {
            const int32_t nt = plan.tasks[static_cast<size_t>(i)].n_tokens();
            sum_tok += nt;
            if (nt > 1) ++n_multi;
        }
        std::fprintf(stderr,
                     "[PF] union 命中分布：%d 个专家 / %d 次命中，其中 %d 个被多次命中\n",
                     plan.n_tasks(), sum_tok, n_multi);
        std::fflush(stderr);
    }

    // ---- 相遇式分配（用户定的顺序：驻留卡 -> token 共用排序 -> GPU/CPU 相遇）----
    //
    //   * 任务表已按 n_tokens 降序（上面 stable_sort）——共用最多的在 head
    //   * GPU 从 head 取：先看有没有卡已驻留该专家（peek），有就给那张卡；
    //     都没有才按负载轮转
    //   * CPU 从 tail 取（共用最少的）
    //   * 两个游标相遇即停（谁快谁多拿）
    //
    // 用互斥锁保护头尾游标：fetch_add / fetch_sub 在边界上会交叠（同一任务
    // 两边都拿到，或都跳过），任务数只有 8~14 个，锁的开销可忽略。
    std::mutex meet_mu;
    int32_t meet_head = 0;
    int32_t meet_tail = plan.n_tasks() - 1;
    auto take_head = [&]() -> int32_t {
        std::lock_guard<std::mutex> lk(meet_mu);
        if (meet_head > meet_tail) return -1;
        return meet_head++;
    };
    auto take_tail = [&]() -> int32_t {
        std::lock_guard<std::mutex> lk(meet_mu);
        if (meet_head > meet_tail) return -1;
        return meet_tail--;
    };

    // CPU lane 与 GPU **并发**：CPU 的结果先累加到 cpu_acc，
    // 等 out 下载（覆盖式）完成后再加到 out_all。
    std::vector<float> cpu_acc(static_cast<size_t>(n_tok) * out_stride, 0.0f);
    std::atomic<int32_t> cpu_fail{0};
    std::thread cpu_th;
    if (kEnableS2 && n_cpu_tasks > 0) {
        cpu_th = std::thread([&]() {
            struct CpuLane {
                MoeWorkspace ws;
                std::vector<float> buf;
            };
            std::vector<CpuLane> lanes_cpu(static_cast<size_t>(n_cpu_tasks));
            for (auto& lc : lanes_cpu) {
                lc.ws.reserve(p);
                lc.ws.force_cpu = true;   // 必须只用 CPU（否则和 GPU 段竞态）
                lc.buf.assign(static_cast<size_t>(dim), 0.0f);
            }
            int32_t got = 0;
            for (;;) {
                if (got >= n_cpu_tasks) break;          // 配额上限
                const int32_t ci = take_tail();          // 从尾部领
                if (ci < 0) break;                       // 相遇
                CpuLane& lc = lanes_cpu[static_cast<size_t>(got)];
                ++got;
                const UnionTask& task =
                    plan.tasks[static_cast<size_t>(order[static_cast<size_t>(ci)])];
                if (cpu_fail.load() != 0) break;
                if (kTrace) {
                    std::fprintf(stderr, "[PF] cpu task %d expert=%d n_tok=%d\n",
                                 ci, task.expert, task.n_tokens());
                    std::fflush(stderr);
                }
                ExpertWeights ew;
                std::string e1;
                if (!slice_expert(w, task.expert, &ew, &e1)) {
                    ++cpu_fail;
                    break;
                }
                for (int32_t m = 0; m < task.n_tokens(); ++m) {
                    const int32_t tk = task.tokens[static_cast<size_t>(m)];
                    const float* xt = x_all + static_cast<int64_t>(tk) * x_stride;
                    std::string e2;
                    if (!expert_forward(ew, p, xt, &lc.ws, lc.buf.data(), &e2)) {
                        ++cpu_fail;
                        break;
                    }
                    axpy_f32(cpu_acc.data() +
                                 static_cast<int64_t>(tk) * out_stride,
                             lc.buf.data(),
                             task.weights[static_cast<size_t>(m)], dim);
                }
            }
        });
    }

    // ---- 卡池容量比例的轮转序列 ----
    //
    // 未命中驻留时，原来按 ti % streams.size() 均分。但两张卡的池容量
    // 可能差很多（实测卡0 1371 槽 / 卡1 314 槽 = 4.4 : 1）。均分会让小池
    // 装不下本层分到的专家 -> 同层内互相驱逐、刚搬进来又要挪走。
    // 这里按 total_slots() 的比例展开一个循环序列，分配时按序列取。
    std::vector<size_t> card_rr;
    {
        const size_t ns = streams.size();
        if (ns > 0) {
            std::vector<int64_t> w(ns, 1);
            int64_t tot = 0;
            for (size_t si = 0; si < ns; ++si) {
                const ExpertResidentPool* pl =
                    streams[si] ? streams[si]->resident_pool() : nullptr;
                int64_t c = (pl != nullptr) ? pl->total_slots() : 0;
                if (c <= 0) c = 1;
                w[si] = c;
                tot += c;
            }
            int64_t nseq = std::min<int64_t>(tot, 2048);
            if (nseq < static_cast<int64_t>(ns)) nseq = ns;
            card_rr.reserve(static_cast<size_t>(nseq) + ns);
            for (size_t si = 0; si < ns; ++si) {
                int64_t cnt = w[si] * nseq / (tot > 0 ? tot : 1);
                if (cnt < 1) cnt = 1;
                for (int64_t k = 0; k < cnt; ++k) card_rr.push_back(si);
            }
            if (kTrace) {
                std::fprintf(stderr, "[PF] 卡池比例轮转:");
                for (size_t si = 0; si < ns; ++si) {
                    int64_t c = 0;
                    for (size_t q = 0; q < card_rr.size(); ++q) {
                        if (card_rr[q] == si) ++c;
                    }
                    std::fprintf(stderr, " 卡%zu=%lld/%lld", si,
                                 (long long)c, (long long)card_rr.size());
                }
                std::fprintf(stderr, "\n");
                std::fflush(stderr);
            }
        }
    }

    for (;;) {
        if (!kEnableS2) break;
        const int32_t ti = take_head();
        if (ti < 0) break;                 // 与 CPU 相遇
        const UnionTask& task = plan.tasks[static_cast<size_t>(order[static_cast<size_t>(ti)])];
        if (kTrace) {
            std::fprintf(stderr,
                         "[PF] union task %d/%d expert=%d n_tok=%d ...\n", ti,
                         plan.n_tasks(), task.expert, task.n_tokens());
            std::fflush(stderr);
        }
        // 固定用 streams[0]。
        //
        // 试过按专家 ID 选卡（`expert_streams[expert % n]`，与 decode 一致），
        // 结果是**更早**就失败：第 0 层就报
        //   "forward_multi_x: ensure_resident 失败: ResidentPool: H2D 失败"。
        // 说明 forward_multi_x 这条新路径**没有实现跨卡专家分发** ——
        // 它要求专家所在池与流的卡一致，否则 H2D 就错。
        // decode 用的 es->forward 有这套处理，所以 decode 双卡是好的。
        //
        // 派卡策略：**优先已经持有该专家的那张卡**。
        //
        // 谁有就派给谁，避免同一个专家在两张卡的池里各存一份（那样 PCIe
        // 流量翻倍，实测比单卡还慢：每层 335 ms vs 250~290 ms）。
        // 都没命中时按任务序号轮转，把负载摊开。
        size_t si_buf = 0;
        bool resident_hit = false;
        for (size_t si = 0; si < streams.size(); ++si) {
            if (streams[si] == nullptr) continue;
            ExpertResidentPool* pool = streams[si]->resident_pool();
            if (pool == nullptr) continue;
            if (pool->peek(ws->last_layer, task.expert, 0) != nullptr) {
                si_buf = si;
                resident_hit = true;
                break;
            }
        }
        if (!resident_hit) {
            // 按卡池容量比例轮转（不再是简单的 ti % streams.size()）。
            //
            // 依据：n=1024 时一层并集有 273 个专家，两张池的槽位是
            // 卡0 1371 / 卡1 314（=104 个专家）。如果用 %2 均分，
            // 卡1 会分到 136 个专家 = 409 槽 > 314 -> 同一层内就互相
            // 驱逐、重传（这就是「专家复用了还被重传」的来源）。
            si_buf = card_rr.empty()
                         ? 0
                         : card_rr[static_cast<size_t>(ti) % card_rr.size()];
        }
        ExpertStream* es = streams[si_buf];
        (void)cudaSetDevice(es->device());
        es->set_layer(ws->last_layer);
        if (!es->forward_multi_x(
                w.gate_exps, w.up_exps, w.down_exps, task.expert,
                devbufs[si_buf].x, dim, task.tokens.data(),
                task.weights.data(), task.n_tokens(), devbufs[si_buf].out,
                dim, p.dim, p.inter_dim, p.swiglu_limit, p.n_experts, error)) {
            mxfail = (error != nullptr && !error->empty())
                         ? *error
                         : std::string("forward_multi_x 失败");
            break;
        }
        if (kTrace && (ti % 50 == 0 || ti == plan.n_tasks() - 1)) {
            std::fprintf(stderr, "[PF] union task %d 完成\n", ti);
            std::fflush(stderr);
        }
    }

    // ---- CPU lane 的任务在 out 下载**之后**执行（见步骤 5 后面）----
    //
    // 原来放在这里，结果是错的：CPU lane 用 axpy_f32 把结果累加进 out_all
    // （主机缓冲），而步骤 5 的 cudaMemcpyAsync(out_all, d_out, ...) 是**覆盖**
    // 而不是累加，把 CPU 算出来的专家整块冲掉了。
    // 症状：第 0 层并集与逐 token 就差 0.44 —— 正好是一个专家贡献的量级。
    // （DSV41_MOE_AB=1 实测；微对比显示单专家两边一致到 1e-8，
    //  所以问题不在池/内核，而在这一步的顺序。）

    // ---- 微对比：一个专家 × 一个 token ----
    //
    // ref = decode 路径：slice_expert 从主机权重切片 + expert_forward（已知正确）
    // got = 并集路径：forward_multi_x，权重从**常驻池**取
    //
    // 两者只差一件事：权重来源。所以只要 got != ref，就锁定在常驻池供权
    // （key 错位 -> 拿到别的专家/别的层的权重，误差随层数放大）；
    // 若相等，则锁定在 rpe/维度传参。
    if (kMicro && plan.n_tasks() > 0) {
        const UnionTask& t0 =
            plan.tasks[static_cast<size_t>(order[0])];
        if (t0.n_tokens() > 0) {
            const int32_t tk0 = t0.tokens[0];
            const float* xt = x_all + static_cast<int64_t>(tk0) * x_stride;
            MoeWorkspace tmp;
            tmp.reserve(p);
            ExpertWeights ew;
            std::string e1;
            std::vector<float> ref(static_cast<size_t>(dim), 0.0f);
            if (!slice_expert(w, t0.expert, &ew, &e1) ||
                !expert_forward(ew, p, xt, &tmp, ref.data(), &e1)) {
                std::fprintf(stderr, "[MICRO] ref 失败: %s\n", e1.c_str());
                std::fflush(stderr);
            } else {
                static float* d_micro = nullptr;
                (void)cudaSetDevice(streams[0]->device());
                if (d_micro == nullptr) {
                    (void)cudaMalloc(&d_micro,
                                     static_cast<size_t>(dim) * sizeof(float));
                }
                if (d_micro != nullptr) {
                    (void)cudaMemsetAsync(d_micro, 0,
                                          static_cast<size_t>(dim) * sizeof(float),
                                          matvec_stream());
                    int32_t one_tok = tk0;
                    float one_w = t0.weights[0];
                    std::string e2;
                    ExpertStream* es0 = streams[0];
                    es0->set_layer(ws->last_layer);
                    if (!es0->forward_multi_x(
                            w.gate_exps, w.up_exps, w.down_exps, t0.expert,
                            devbufs[0].x,
                            dim, &one_tok, &one_w, 1, d_micro, dim, p.dim,
                            p.inter_dim, p.swiglu_limit, p.n_experts, &e2)) {
                        std::fprintf(stderr, "[MICRO] got 失败: %s\n", e2.c_str());
                        std::fflush(stderr);
                    } else if (cudaStreamSynchronize(matvec_stream()) ==
                               cudaSuccess) {
                        std::vector<float> got(static_cast<size_t>(dim), 0.0f);
                        (void)cudaMemcpy(got.data(), d_micro,
                                         static_cast<size_t>(dim) * sizeof(float),
                                         cudaMemcpyDeviceToHost);
                        double mx = 0.0, sref = 0.0, sgot = 0.0;
                        int32_t imx = -1;
                        for (int32_t i = 0; i < dim; ++i) {
                            const double expect =
                                static_cast<double>(ref[static_cast<size_t>(i)]) *
                                static_cast<double>(one_w);
                            const double d =
                                std::fabs(static_cast<double>(
                                              got[static_cast<size_t>(i)]) - expect);
                            if (d > mx) { mx = d; imx = i; }
                            sref += expect * expect;
                            sgot += static_cast<double>(
                                        got[static_cast<size_t>(i)]) *
                                    static_cast<double>(
                                        got[static_cast<size_t>(i)]);
                        }
                        std::fprintf(stderr,
                                     "[MICRO] layer=%d expert=%d tok=%d w=%.6f\n",
                                     ws->last_layer, t0.expert, tk0, one_w);
                        std::fprintf(stderr,
                                     "[MICRO]   ref_l2=%.6f got_l2=%.6f "
                                     "maxdiff=%.6e @idx=%d\n",
                                     std::sqrt(sref), std::sqrt(sgot), mx, imx);
                        std::fflush(stderr);
                    }
                }
            }
        }
    }

    // ---- 逐任务对拍（DSV41_UNION_MICRO_ALL=1）----
    //
    // 对并集里**每一个**任务（一个专家 + 它名下那批 token）单独跑一次
    // forward_multi_x，和「逐 token 用 expert_forward 加权求和」对比。
    // 单任务微对比只测了第一个专家，看不出是哪个任务有偏差；
    // 这里逐层扫，直接指出 expert 号。
    if (kMicroAll && plan.n_tasks() > 0) {
        static float* d_one = nullptr;
        static int32_t d_one_dev = -1;
        const int32_t dev_task = streams[0]->device();
        (void)cudaSetDevice(dev_task);
        // 必须显式在 streams[0] 的设备上分配：cudaMalloc 跟着「当前设备」走，
        // 而进到这里时当前设备可能还停在另一张卡上（共享专家/并集切过卡），
        // 那样所有 D2H 都是跨卡 -> 段错误（上一版 rc=139 就是这么崩的）。
        if (d_one == nullptr || d_one_dev != dev_task) {
            if (d_one != nullptr) (void)cudaFree(d_one);
            d_one = nullptr;
            if (cudaMalloc(&d_one,
                           static_cast<size_t>(n_tok) * dim * sizeof(float)) ==
                cudaSuccess) {
                d_one_dev = dev_task;
            } else {
                std::fprintf(stderr, "[TASK] 缓冲分配失败 dev=%d\n", dev_task);
                std::fflush(stderr);
            }
        }
        MoeWorkspace ref_ws;
        ref_ws.reserve(p);
        std::vector<float> ref(static_cast<size_t>(dim), 0.0f);
        std::vector<float> tmpbuf(static_cast<size_t>(dim), 0.0f);
        std::vector<float> got(static_cast<size_t>(dim), 0.0f);
        // 逐 token 的精确累加（主机 float），用全部任务累出来，
        // 之后和 out_all（并集自己的结果）逐 token 比 —— 这样能把
        // 「并集累加」和「调用方加共享专家」两件事一刀切开。
        std::vector<float> acc(static_cast<size_t>(n_tok) * dim, 0.0f);
        double worst = 0.0;
        int32_t worst_e = -1;
        int32_t n_bad = 0;
        for (int32_t ti = 0; ti < plan.n_tasks() && d_one != nullptr; ++ti) {
            const UnionTask& task = plan.tasks[static_cast<size_t>(
                order[static_cast<size_t>(ti)])];
            std::fill(ref.begin(), ref.end(), 0.0f);
            ExpertWeights ew;
            std::string e1;
            if (!slice_expert(w, task.expert, &ew, &e1)) continue;
            for (int32_t m = 0; m < task.n_tokens(); ++m) {
                const int32_t tk = task.tokens[static_cast<size_t>(m)];
                if (!expert_forward(ew, p,
                                    x_all + static_cast<int64_t>(tk) * x_stride,
                                    &ref_ws, tmpbuf.data(), &e1)) {
                    continue;
                }
                const float ww = task.weights[static_cast<size_t>(m)];
                for (int32_t i = 0; i < dim; ++i) {
                    acc[static_cast<size_t>(tk) * dim + static_cast<size_t>(i)] +=
                        ww * tmpbuf[static_cast<size_t>(i)];
                    if (m == 0) {
                        ref[static_cast<size_t>(i)] +=
                            ww * tmpbuf[static_cast<size_t>(i)];
                    }
                }
            }
            (void)cudaMemsetAsync(d_one, 0,
                                  static_cast<size_t>(n_tok) * dim * sizeof(float),
                                  matvec_stream());
            // 只测本任务的**第一个 token**。
            //
            // forward_multi_x 把加权结果写到 d_out + token下标*dim，用的是
            // 批内下标（可能 >0），所以缓冲必须按 n_tok*dim 分配，取结果也要
            // 按该下标取行。上一版只分配了 dim 个 float -> 越界写 -> rc=139。
            int32_t one_tok[1];
            float one_w[1];
            const int32_t nt = 1;
            one_tok[0] = task.tokens[0];
            one_w[0] = task.weights[0];
            std::string e2;
            ExpertStream* es0 = streams[0];
            es0->set_layer(ws->last_layer);
            if (!es0->forward_multi_x(
                    w.gate_exps, w.up_exps, w.down_exps, task.expert,
                    devbufs[0].x, dim,
                    one_tok, one_w, nt, d_one, dim, p.dim, p.inter_dim,
                    p.swiglu_limit, p.n_experts, &e2)) {
                std::fprintf(stderr, "[TASK] expert=%d 失败: %s\n", task.expert,
                             e2.c_str());
                std::fflush(stderr);
                continue;
            }
            if (cudaStreamSynchronize(matvec_stream()) != cudaSuccess) break;
            (void)cudaMemcpy(
                got.data(),
                d_one + static_cast<int64_t>(one_tok[0]) * dim,
                static_cast<size_t>(dim) * sizeof(float),
                cudaMemcpyDeviceToHost);
            double mx = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                const double d = std::fabs(static_cast<double>(got[static_cast<size_t>(i)]) -
                                           static_cast<double>(ref[static_cast<size_t>(i)]));
                if (d > mx) mx = d;
            }
            if (mx > 1e-4) ++n_bad;
            if (mx > worst) { worst = mx; worst_e = task.expert; }
        }
        // 注意：真正的比较必须放在「D2H 下载 + CPU lane 累加」之后，
        // 否则读到的 out_all 还是空的（上一版就踩了这个，得到假的 0.4 差）。
        // 这里先把精确累加存到函数级静态里，留给后面的比较用。
        g_acc_sum.assign(acc.begin(), acc.end());
        std::fflush(stderr);

        std::fprintf(stderr,
                     "[TASK] layer=%2d tasks=%d 最大差 %.3e (expert=%d) 超阈=%d\n",
                     ws->last_layer, plan.n_tasks(), worst, worst_e, n_bad);
        std::fflush(stderr);
    }

    // 并集任务排完之后必须把设备同步干净，再做下载/共享专家。
    //
    // 双卡下少这一步会挂死在第一个共享专家（实测："[PF] 共享专家 tok 0 begin"
    // 之后不返回）；单卡不需要，但也无害。并集循环里每个任务都是异步入队的，
    // 而 expert_forward 走的是另一套流的调度，两边没对齐就会互相等。
    if (mxfail.empty()) {
        if (kTrace) {
            std::fprintf(stderr, "[PF] union 结束，同步每张用到的卡\n");
            std::fflush(stderr);
        }
        int32_t dev_keep = -1;
        (void)cudaGetDevice(&dev_keep);
        cudaError_t es = cudaSuccess;
        // 只同步当前设备是不够的：并集可能在别的卡上也排了工作，
        // 那些卡没同步干净时，后续靠隐式切卡的调用会挂住
        // （实测：第 0 层靠显式切卡能过，第 1 层 attention 的隐式切卡就挂）。
        for (size_t si = 0; si < streams.size() && es == cudaSuccess; ++si) {
            if (streams[si] == nullptr) continue;
            const int32_t d = streams[si]->device();
            if (d < 0) continue;
            if (cudaSetDevice(d) != cudaSuccess) continue;
            es = cudaDeviceSynchronize();
        }
        (void)cudaSetDevice(dev_keep);
        if (es != cudaSuccess) {
            if (kTrace) {
                std::fprintf(stderr, "[PF] union 同步失败: %s\n",
                             cudaGetErrorString(es));
                std::fflush(stderr);
            }
            if (error) {
                *error = std::string("batch: 并集后同步失败: ") +
                         cudaGetErrorString(es);
            }
            return false;
        }
        if (kTrace) {
            std::fprintf(stderr, "[PF] union 同步完成\n");
            std::fflush(stderr);
        }
    }
    if (!mxfail.empty()) {
        // 并集路径走不通：**直接返回 false，不在这里做逐 token 回退**。
        //
        // 原来这里会拿同一个 ws 递归调 moe_forward_token。实测那样会卡死：
        // forward_prefill_batch 里第 0 层 530 秒都结束不了（GPU 6~18%、
        // 温度 36°C、显存恒定）。这个 ws 是调用方每层新建的共享工作区，
        // 状态和单 token 主路径用的长期 workspace 不一致，不能混用。
        //
        // 现在把回退的责任交给调用方：它手上有每个 token 自己的 ffn_ws，
        // 那条路已验证可跑通。这里只负责把原因说清楚。
        static int warned = 0;
        if (warned < 3) {
            std::fprintf(stderr, "[S2] 批量 MoE 不可用，交由调用方回退：%s\n",
                         mxfail.c_str());
            ++warned;
        }
        if (ws->resident_pool != nullptr) {
            ws->resident_pool->release_compute_zone();
        }
        if (error) *error = "批量 MoE 不可用: " + mxfail;
        return false;
    }
    block_profile().moe_experts_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - _t_exp0).count();

    // ---- 5. out 下载 ----
    // 先打一句**不碰 CUDA** 的日志，再调 cudaGetDevice。
    // 否则分不清「卡在上一句」还是「卡在第一个 CUDA 调用上」——
    // 前者说明代码没走到这，后者说明 CUDA 上下文已经被挂住了。
    if (kTrace) {
        std::fprintf(stderr, "[PF] out 下载 开始 n_tok=%d\n", n_tok);
        std::fflush(stderr);
        int dev_now = -1;
        const cudaError_t ed = cudaGetDevice(&dev_now);
        std::fprintf(stderr, "[PF] out 下载 cudaGetDevice=%d dev=%d\n",
                     static_cast<int>(ed), dev_now);
        std::fflush(stderr);
    }
    // 汇总：每张卡各有一份 out，逐卡下载后**累加**到 out_all。
    for (int32_t tk = 0; tk < n_tok; ++tk) {
        std::memset(out_all + static_cast<int64_t>(tk) * out_stride, 0,
                    static_cast<size_t>(dim) * sizeof(float));
    }
    {
        std::vector<float> dl(static_cast<size_t>(dim), 0.0f);
        for (size_t si = 0; si < streams.size(); ++si) {
            if (streams[si] == nullptr || devbufs[si].out == nullptr) continue;
            (void)cudaSetDevice(devbufs[si].dev);
            if (cudaStreamSynchronize(matvec_stream()) != cudaSuccess) {
                if (error) *error = "batch: 同步失败";
                return false;
            }
            for (int32_t tk = 0; tk < n_tok; ++tk) {
                const cudaError_t e =
                    cudaMemcpy(dl.data(),
                               devbufs[si].out + static_cast<int64_t>(tk) * dim,
                               static_cast<size_t>(dim) * sizeof(float),
                               cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) {
                    if (kTrace) {
                        std::fprintf(stderr, "[PF] out 下载 tk=%d 失败: %s\n", tk,
                                     cudaGetErrorString(e));
                        std::fflush(stderr);
                    }
                    if (error) *error = "batch: out 下载失败";
                    return false;
                }
                for (int32_t i = 0; i < dim; ++i) {
                    out_all[static_cast<int64_t>(tk) * out_stride + i] +=
                        dl[static_cast<size_t>(i)];
                }
            }
        }
    }
    if (kTrace) {
        std::fprintf(stderr, "[PF] out 下载 已入队，准备同步\n");
        std::fflush(stderr);
    }
    {
        const cudaError_t e = cudaStreamSynchronize(matvec_stream());
        if (e != cudaSuccess) {
            if (kTrace) {
                std::fprintf(stderr, "[PF] out 下载 同步失败: %s\n",
                             cudaGetErrorString(e));
                std::fflush(stderr);
            }
            if (error) *error = "batch: 同步失败";
            return false;
        }
    }
    if (kTrace) {
        std::fprintf(stderr, "[PF] out 下载 同步完成\n");
        std::fflush(stderr);
    }

    // ---- CPU lane 结果并回：等下载（覆盖式）完成，再加 cpu_acc ----
    //
    // CPU lane 现在与 GPU **并发**（相遇式分配：GPU 从 head 取、CPU 从 tail 取）。
    // 因为步骤 5 的 out 下载是覆盖式的，CPU 不能直接写 out_all，所以先累加到
    // cpu_acc，这里再加回去。
    if (cpu_th.joinable()) cpu_th.join();
    if (cpu_fail.load() != 0) {
        if (error) *error = "batch: CPU lane 专家计算失败";
        return false;
    }
    for (int32_t tk = 0; tk < n_tok; ++tk) {
        const int64_t off = static_cast<int64_t>(tk) * out_stride;
        for (int32_t i = 0; i < dim; ++i) {
            out_all[off + i] += cpu_acc[static_cast<size_t>(off) +
                                        static_cast<size_t>(i)];
        }
    }
    if (kTrace && n_cpu_tasks > 0) {
        std::fprintf(stderr, "[PF] cpu lane 完成（并回 out_all）\n");
        std::fflush(stderr);
    }

    // 逐 token 比较（放在 D2H 下载和 CPU lane 累加之后，才是有效比较）：
    // 并集实际结果 out_all vs 主机精确累加 g_acc_sum。
    // 只含路由专家（include_shared=false），所以能把「并集累加」和
    // 「调用方加共享专家」两件事分开。
    if (kMicroAll && !g_acc_sum.empty()) {
        for (int32_t tk = 0; tk < n_tok; ++tk) {
            double mx = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                const double d = std::fabs(
                    static_cast<double>(
                        out_all[static_cast<int64_t>(tk) * out_stride + i]) -
                    static_cast<double>(
                        g_acc_sum[static_cast<size_t>(tk) * dim +
                                  static_cast<size_t>(i)]));
                if (d > mx) mx = d;
            }
            std::fprintf(stderr,
                         "[SUM] layer=%2d tok=%d 并集vs精确 最大差 %.3e\n",
                         ws->last_layer, tk, mx);
        }
        std::fflush(stderr);
    }

    // ---- 对拍：主机按「路由顺序」重算 vs 并集实际结果（DSV41_AB_ORDER=1）----
    //
    // 两边用**同一份 picks/pickw**，专家集合与权重完全相同，唯一区别是
    // 累加在哪里、按什么顺序：
    //   并集：GPU 上按 expert id 升序累加（并按卡求和）
    //   这里：主机上按路由顺序 j=0..k-1 累加
    // 差 ≤1e-5 -> 0.42 是浮点顺序；仍 ~0.4 -> GPU 侧算的与主机侧不是同一组。
    if (kAbOrder) {
        MoeWorkspace ref_ws;
        ref_ws.reserve(p);
        std::vector<float> acc(static_cast<size_t>(dim), 0.0f);
        std::vector<float> one(static_cast<size_t>(dim), 0.0f);
        const int32_t kk = p.n_used;
        for (int32_t t = 0; t < n_tok; ++t) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int32_t j = 0; j < kk; ++j) {
                const int32_t e = picks[static_cast<size_t>(t) * kk + j];
                const float ww = pickw[static_cast<size_t>(t) * kk + j];
                ExpertWeights ew;
                std::string e1;
                if (!slice_expert(w, e, &ew, &e1)) continue;
                if (!expert_forward(ew, p,
                                    x_all + static_cast<int64_t>(t) * x_stride,
                                    &ref_ws, one.data(), &e1)) {
                    continue;
                }
                for (int32_t i = 0; i < dim; ++i) {
                    acc[static_cast<size_t>(i)] +=
                        ww * one[static_cast<size_t>(i)];
                }
            }
            double mx = 0.0, s1 = 0.0, s2 = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                const double a = static_cast<double>(
                    out_all[static_cast<int64_t>(t) * out_stride + i]);
                const double b = static_cast<double>(acc[static_cast<size_t>(i)]);
                const double d = std::fabs(a - b);
                if (d > mx) mx = d;
                s1 += a * a;
                s2 += b * b;
            }
            std::fprintf(stderr,
                         "[ABO] layer=%2d tok=%d |union|=%.4f |host|=%.4f "
                         "maxdiff=%.3e\n",
                         ws->last_layer, t, std::sqrt(s1), std::sqrt(s2), mx);
        }
        std::fflush(stderr);
    }

    // ---- 6. 逐 token 加共享专家（与单 token 路径一致：不乘路由权重）----
    //
    // include_shared=false 时整段跳过，由调用方用**每个 token 自己的**
    // ffn_ws 去做（与单 token 路径完全同构）。
    //
    // 为什么必须能跳过：这里用的是调用方那个共享的 ws，实测
    // expert_forward(w.shared, ...) 第一次调用就挂死（日志停在
    // "[PF] 共享专家 tok 0 begin" 再也不返回）。和上面内部递归回退是同一类
    // 根因 —— 共享 workspace 不能拿来做需要 per-token 状态的子层计算。
    if (include_shared) {
        auto st0 = std::chrono::steady_clock::now();
        for (int32_t tk = 0; tk < n_tok; ++tk) {
            const float* xt = x_all + static_cast<int64_t>(tk) * x_stride;
            if (kTrace) {
                std::fprintf(stderr, "[PF] 共享专家 tok %d begin\n", tk);
                std::fflush(stderr);
            }
            if (!expert_forward(w.shared, p, xt, ws, ws->down_out.data(),
                                error)) {
                if (error && error->empty()) *error = "batch: 共享专家失败";
                return false;
            }
            if (kTrace) {
                std::fprintf(stderr, "[PF] 共享专家 tok %d end\n", tk);
                std::fflush(stderr);
            }
            add_f32(out_all + static_cast<int64_t>(tk) * out_stride,
                    ws->down_out.data(), dim);
        }
        block_profile().moe_shared_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - st0).count();
    }

    // ---- 7. 三区：释放计算区 ----
    //
    // 只有本函数自己把活干完了才释放。include_shared=false 时共享专家由调用方
    // 接着做，它还要用这个计算区 —— 这里先释放会让它拿不到区而挂住。
    // 所有权跟「谁做最后一步」走。
    if (include_shared && ws->resident_pool != nullptr) {
        ws->resident_pool->release_compute_zone();
    }
    return true;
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
            std::vector<int32_t> eks;     // 对应的「路由下标」(0..n_used-1)，用于最后固定顺序求和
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

        // ★ 固定求和顺序：每个专家把自己的输出写进 expert_out[k]（k = 路由下标），
        //   最后按 k = 0..n_used-1 的顺序相加 —— 与「哪个 lane 先算完」「一次领几个」
        //   无关。原来是每个 lane 自己累加、最后按 lane 顺序加，求和顺序跟着
        //   动态认领的时序变，float 舍入也随之变（模型对这点扰动极其敏感）。
        std::vector<float> expert_out(
            static_cast<size_t>(p.n_used) * static_cast<size_t>(p.dim), 0.0f);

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

        // ---- 先看驻留卡：哪个专家已经在某张卡的池里 -> 优先派给那张卡 ----
        //
        // 之前是纯「谁先抢到谁算」，不看池。同一个专家可能被两张卡各加载一份；
        // 实测常驻池总命中率只有 21%（卡0 35.6%、卡1 5.8%）。
        // 这里只做一次 peek（不搬运），命中的就预留给对应卡的 lane 直接算。
        std::vector<int32_t> prefer(static_cast<size_t>(p.n_used), -1);
        for (int32_t k = 0; k < p.n_used; ++k) {
            const int32_t eid = r.experts[static_cast<size_t>(k)];
            for (int32_t si = 0; si < n_streams; ++si) {
                ExpertStream* s2 = ws->expert_streams[static_cast<size_t>(si)];
                if (s2 == nullptr || !s2->ready()) continue;
                ExpertResidentPool* pl = s2->resident_pool();
                if (pl == nullptr) continue;
                if (pl->peek(ws->last_layer, eid, 0) != nullptr) {
                    prefer[static_cast<size_t>(k)] = si;
                    break;
                }
            }
        }
        std::vector<std::vector<int32_t>> reserved(static_cast<size_t>(n_streams));
        for (int32_t k = 0; k < p.n_used; ++k) {
            const int32_t si = prefer[static_cast<size_t>(k)];
            if (si >= 0 && si < n_streams) {
                reserved[static_cast<size_t>(si)].push_back(k);
            }
        }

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
                bool first_round = true;
                while (true) {
                    lane.eids.clear();
                    lane.wws.clear();
                    lane.eks.clear();
                    // 第一轮先拿「驻留卡就是本 lane」的任务（不参与争抢）
                    if (first_round) {
                        first_round = false;
                        for (int32_t kk : reserved[static_cast<size_t>(i)]) {
                            lane.eids.push_back(r.experts[static_cast<size_t>(kk)]);
                            lane.wws.push_back(r.weights[static_cast<size_t>(kk)]);
                            lane.eks.push_back(kk);
                        }
                    }
                    while (static_cast<int32_t>(lane.eids.size()) < kPullGpu) {
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) break;
                        // 驻留任务已经预留给对应的卡，别的 lane 不抢
                        if (prefer[static_cast<size_t>(k)] >= 0) continue;
                        lane.eids.push_back(r.experts[static_cast<size_t>(k)]);
                        lane.wws.push_back(r.weights[static_cast<size_t>(k)]);
                        lane.eks.push_back(k);
                    }
                    if (lane.eids.empty()) break;
                    lane_taken[i].fetch_add(
                        static_cast<int32_t>(lane.eids.size()),
                        std::memory_order_relaxed);
                    const auto _fb0 = std::chrono::steady_clock::now();
                    // 逐专家写进自己的槽位 expert_out[k]，这样最后的求和顺序固定。
                    // （forward_batch 内部是 zero(acc) -> axpy -> 覆盖写 y，
                    //   所以不能像原来那样多批都写同一个 lane.out —— 后一批会
                    //   把前一批覆盖掉。）
                    bret = true;
                    for (size_t j = 0; j < lane.eids.size() && bret; ++j) {
                        const int32_t kk = lane.eks[j];
                        bret = es->forward_batch(
                            w.gate_exps, w.up_exps, w.down_exps,
                            &lane.eids[j], &lane.wws[j], 1, x,
                            expert_out.data() + static_cast<size_t>(kk) * p.dim,
                            p.dim, p.inter_dim,
                            p.swiglu_limit, 384, &e);
                    }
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
                    lane.eks.clear();
                    while (static_cast<int32_t>(lane.eids.size()) < kPullCpu) {
                        // ★ 先占名额，再领专家号。
                        //
                        // 原来顺序反了：先 `k = next_expert.fetch_add(1)`，再去 CAS
                        // 抢 cpu_taken 的名额，抢不到就 break —— 这时 **k 已经被取走
                        // 且被丢弃**，没有任何别的 lane 会再拿到它。于是每层都会
                        // 少算一个专家（kCpuExperts=1 → 6 个路由专家只算了 5 个）。
                        //
                        // 这是 2026-11-28 f396662「动态分工」引入的。二分定位证据：
                        //   75cb06f(good) → f396662(bad) → 120fa0a(把 CPU lane 默认关掉=g ood)
                        //   而当前代码把 kCpuExperts 默认改回 1，于是又坏了。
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
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) {
                            // 领到越界：把名额还回去，别让 cpu_taken 虚高
                            (void)cpu_taken.fetch_sub(1, std::memory_order_relaxed);
                            break;
                        }
                        if (prefer[static_cast<size_t>(k)] >= 0) {
                            // 驻留任务留给对应的卡：把名额退回去，继续领下一个
                            (void)cpu_taken.fetch_sub(1, std::memory_order_relaxed);
                            continue;
                        }
                        lane.eids.push_back(r.experts[static_cast<size_t>(k)]);
                        lane.wws.push_back(r.weights[static_cast<size_t>(k)]);
                        lane.eks.push_back(k);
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
                    // 写进该专家自己的槽位（按路由下标），不累加到 lane.out ——
                    // 最后统一按 k 顺序求和，结果与调度时序无关。
                    {
                        const int32_t kk = lane.eks[j];
                        float* dst = expert_out.data() +
                                     static_cast<size_t>(kk) * p.dim;
                        const float ww = lane.wws[j];
                        for (int32_t d = 0; d < p.dim; ++d) {
                            dst[d] = ww * tmp[static_cast<size_t>(d)];
                        }
                    }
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

        // ★ 固定求和顺序：按路由下标 k = 0..n_used-1 相加。
        // 原来是「每个 lane 自己累加 -> 最后按 lane 下标加」，而 lane 下标
        // 对应哪些专家取决于动态认领的时序，float 求和顺序因此每次都不同。
        // 现在每个专家的加权结果都在 expert_out[k]，按 k 顺序加就与调度无关。
        for (int32_t k = 0; k < p.n_used; ++k) {
            const float* src =
                expert_out.data() + static_cast<size_t>(k) * p.dim;
            for (int32_t d = 0; d < p.dim; ++d) {
                y[static_cast<size_t>(d)] += src[d];
            }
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