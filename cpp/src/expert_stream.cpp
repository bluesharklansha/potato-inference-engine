// ============================================================================
// expert_stream.cpp
// ============================================================================
#include "expert_stream.hpp"
#include "gpu_weights.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "cuda/moe_kernels.cuh"
#include "cuda/expert_mover.cuh"
#include "expert_resident.hpp"
#include "cuda/gemv_iq2.cuh"
#include "cuda/iq1s.cuh"
#include "cuda/gemv_iq2xs.cuh"
#include "ops.hpp"

namespace dsv41 {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// 该量化类型能否走 GPU 专家路径。
///
/// 19 = IQ1_S，16 = IQ2_XXS，17 = IQ2_XS，22 = IQ2_S，18 = IQ3_XXS。
///
/// GSQ-RCO-IQ2_XS 这套模型的专家权重是**按层混合**的（GGUF 头统计）：
///     16 IQ2_XXS  76 个张量
///     17 IQ2_XS   27 个张量
///     22 IQ2_S    16 个张量（层 8 的 down 就是它）
///     18 IQ3_XXS   1 个张量（blk.23.ffn_down_exps）
/// 少认一种，对应层的 forward_batch 就返回 false。双卡 lane 路径里
/// 那是致命的（moe_forward 直接 return false），模型会停在那一层。
bool type_ok(int32_t t) {
    return t == 19 || t == 16 || t == 17 || t == 22 || t == 18;
}

/// 按张量类型选 GEMV kernel —— **专家 GEMV 的唯一分发入口**。
///
/// ★ 为什么必须只有一个入口：
///   IQ1_S / IQ2_XXS 的分发历史上被复制成 4 份（单专家路径、常驻池
///   双缓冲流水线、纯流式双缓冲流水线、串行路径），只改一处等于没改 ——
///   走的是哪条路径取决于环境变量和卡数，很容易「本地测通了线上还是错」。
///   这个 helper 就是那 4 份的合并点，新增量化类型只改这里。
///
/// 类型 → kernel：
///   19 IQ1_S   -> gemv_iq1s     （iq1s.cu）
///   16 IQ2_XXS -> gemv_iq2_xxs  （gemv_iq2.cu）
///   17 IQ2_XS  -> gemv_iq2_xs   （gemv_iq2xs.cu）
///   22 IQ2_S   -> gemv_iq2_s    （gemv_iq2xs.cu）
///   18 IQ3_XXS -> gemv_iq3_xxs  （gemv_iq2xs.cu）
bool es_gemv_dispatch(int32_t type_id, const void* w, const float* x, float* y,
                      int32_t n_rows, int32_t n_cols, cudaStream_t st) {
    switch (type_id) {
        case 19: {   // IQ1_S
            cuda::GemvIq1sDesc d;
            d.weights = static_cast<const cuda::BlockIQ1S*>(w);
            d.x = x;
            d.y = y;
            d.n_rows = n_rows;
            d.n_cols = n_cols;
            return cuda::gemv_iq1s(d, st) == cudaSuccess;
        }
        case 16:     // IQ2_XXS
            return cuda::gemv_iq2_xxs(
                       static_cast<const cuda::BlockIQ2XXS*>(w), x, y, n_rows,
                       n_cols, st) == cudaSuccess;
        case 17:     // IQ2_XS
            return cuda::gemv_iq2_xs(
                       static_cast<const cuda::BlockIQ2XS*>(w), x, y, n_rows,
                       n_cols, st) == cudaSuccess;
        case 22:     // IQ2_S
            return cuda::gemv_iq2_s(
                       static_cast<const cuda::BlockIQ2S*>(w), x, y, n_rows,
                       n_cols, st) == cudaSuccess;
        case 18:     // IQ3_XXS
            return cuda::gemv_iq3_xxs(
                       static_cast<const cuda::BlockIQ3XXS*>(w), x, y, n_rows,
                       n_cols, st) == cudaSuccess;
        default:
            return false;
    }
}

}  // namespace

ExpertStream::~ExpertStream() { shutdown(); }

bool ExpertStream::init(int32_t device, int64_t slot_bytes,
                        std::string* error) {
    shutdown();
    if (slot_bytes <= 0) {
        if (error) *error = "slot_bytes 必须为正";
        return false;
    }

#ifdef DSV41_WITH_CUDA
    auto* m = new cuda::ExpertMover();
    // ExpertMover 的 total_bytes 是两块之和
    if (!m->init(slot_bytes * 2, device, error)) {
        delete m;
        return false;
    }
    mover_ = m;
    device_ = device;
    slot_bytes_ = slot_bytes;

    const size_t n = static_cast<size_t>(slot_bytes / sizeof(float));
    host_gate_.assign(n, 0.0f);
    host_up_.assign(n, 0.0f);
    host_act_.assign(n, 0.0f);
    row_scratch_.assign(n, 0.0f);

    // 立即预分配工作缓冲，不等到第一次 forward。
    //
    // 为什么：常驻池在权重加载完之后按「剩余显存」建，
    // 它会把剩下的空间吃干净，之后第一次 forward 想 cudaMalloc
    // 就分配不出来（实测 free=0，cudaMalloc 失败，
    // forward_gpu 静默返回 false，全部专家回退 CPU）。
    //
    // 在 init 阶段先占住，池看到的就是「已经用掉」的显存。
    {
        cudaError_t de = cudaSetDevice(device);
        if (de != cudaSuccess) {
            if (error) *error = std::string("cudaSetDevice: ") +
                                cudaGetErrorString(de);
            delete m;
            mover_ = nullptr;
            return false;
        }
        // d_w_ 按单专家最大张量给：IQ1_S 的 down 是 2304x5120 -> 2.4 MiB，
        // 留 2 倍余量覆盖 IQ2_XXS 等更大的块。
        const int64_t want_w = slot_bytes;
        if (cudaMalloc(&d_w_, static_cast<size_t>(want_w)) != cudaSuccess) {
            if (error) *error = "ExpertStream::init: cudaMalloc d_w_ 失败";
            delete m;
            mover_ = nullptr;
            d_w_ = nullptr;
            return false;
        }
        cap_w_ = want_w;

        const int32_t cap_io_hint = 8192;   // dim/inter 的保守上界
        const size_t io_bytes = static_cast<size_t>(cap_io_hint) * sizeof(float);
        if (cudaMalloc(&d_x_, io_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_, io_bytes) != cudaSuccess ||
            cudaMalloc(&d_out_, io_bytes) != cudaSuccess ||
            cudaMalloc(&d_g_, io_bytes) != cudaSuccess) {
            if (error) *error = "ExpertStream::init: cudaMalloc io 缓冲失败";
            if (d_x_) { cudaFree(d_x_); d_x_ = nullptr; }
            if (d_y_) { cudaFree(d_y_); d_y_ = nullptr; }
            if (d_out_) { cudaFree(d_out_); d_out_ = nullptr; }
            if (d_g_) { cudaFree(d_g_); d_g_ = nullptr; }
            delete m;
            mover_ = nullptr;
            return false;
        }
        cap_io_ = cap_io_hint;
    }

    // ---- H2D/GEMV 交错流水线 ----
    //
    return true;
#else
    (void)device;
    if (error) *error = "未启用 CUDA";
    return false;
#endif
}

void ExpertStream::shutdown() {
#ifdef DSV41_WITH_CUDA
    // 释放持久显存缓冲
    if (d_x_)   { cudaFree(d_x_);   d_x_ = nullptr; }
    if (d_y_)   { cudaFree(d_y_);   d_y_ = nullptr; }
    if (d_g_)   { cudaFree(d_g_);   d_g_ = nullptr; }
    if (d_out_) { cudaFree(d_out_); d_out_ = nullptr; }
    if (d_w_)   { cudaFree(d_w_);   d_w_ = nullptr; }
    cap_io_ = 0;
    cap_w_ = 0;
#endif
    if (mover_) {
        mover_->shutdown();
        delete mover_;
        mover_ = nullptr;
    }
    device_ = -1;
    slot_bytes_ = 0;
    stats_ = ExpertStreamStats{};
}

bool ExpertStream::forward_gpu(const QuantWeight& gate, const QuantWeight& up,
                               const QuantWeight& down, int32_t expert,
                               const float* x, float* out, int32_t dim,
                               int32_t inter, float limit, int32_t n_experts,
                               std::string* error) {
#ifdef DSV41_WITH_CUDA
    if (!mover_ || !mover_->ready()) {
        if (error) *error = "mover 未就绪";
        return false;
    }
    if (!type_ok(gate.type_id) || !type_ok(up.type_id) ||
        !type_ok(down.type_id)) {
        return false;   // 不是错误，让调用方回退
    }

    // 必须切到本流自己的设备。
    //
    // 之前这里没有 cudaSetDevice：调用方（GpuWeightStore / ResidentPool）
    // 可能把当前设备切到了别的卡，导致 cudaMalloc 在错误的上下文里
    // 申请显存 -> 失败 -> forward_gpu 返回 false -> 全部专家回退 CPU。
    // 实测表现为「GPU 专家 0 次」，而显存明明还剩 3 GiB。
    if (device_ >= 0) {
        cudaError_t de = cudaSetDevice(device_);
        if (de != cudaSuccess) {
            if (error) *error = std::string("cudaSetDevice: ") +
                                cudaGetErrorString(de);
            return false;
        }
    }

    const int64_t gb = gate.total_bytes() / n_experts;
    const int64_t ub = up.total_bytes() / n_experts;
    const int64_t db = down.total_bytes() / n_experts;
    const int64_t need = std::max(gb, std::max(ub, db));
    if (need > mover_->slot_capacity()) {
        if (error) *error = "单专家字节超过显存块容量";
        return false;
    }

    if (cudaSetDevice(device_) != cudaSuccess) {
        if (error) *error = "cudaSetDevice 失败";
        return false;
    }

    // ---- 缓冲按需一次性分配，之后复用 ----
    //
    // 早期版本每次都会 cudaMalloc 5 块、cudaFree 5 块。
    // 实测单次专家前向 7.02 ms，而 3 次 GEMV 只占 1.8 ms，
    // 剩下的主要是 malloc/free 触发的驱动同步。
    // 720 次/Token 累积约 3.7 秒，这里改成复用。
    const int64_t want_buf = std::max(need,
                                      static_cast<int64_t>(1) << 20);
    if (d_x_ == nullptr) {
        if (cudaMalloc(&d_x_, static_cast<size_t>(dim) * sizeof(float)) !=
            cudaSuccess) {
            if (error) *error = "cudaMalloc x 失败";
            return false;
        }
    }
    const int32_t cap_io = std::max(dim, inter);
    if (d_y_ == nullptr || cap_io_ < cap_io) {
        if (d_y_) cudaFree(d_y_);
        if (d_out_) cudaFree(d_out_);
        d_y_ = nullptr;
        d_out_ = nullptr;
        if (cudaMalloc(&d_y_, static_cast<size_t>(cap_io) * sizeof(float)) !=
            cudaSuccess) {
            if (error) *error = "cudaMalloc y 失败";
            return false;
        }
        if (cudaMalloc(&d_out_, static_cast<size_t>(cap_io) * sizeof(float)) !=
            cudaSuccess) {
            if (error) *error = "cudaMalloc out 失败";
            return false;
        }
        if (cudaMalloc(&d_g_, static_cast<size_t>(cap_io) * sizeof(float)) !=
            cudaSuccess) {
            if (error) *error = "cudaMalloc g failed";
            return false;
        }
        cap_io_ = cap_io;
    }
    if (d_w_ == nullptr || cap_w_ < want_buf) {
        if (d_w_) cudaFree(d_w_);
        d_w_ = nullptr;
        if (cudaMalloc(&d_w_, static_cast<size_t>(want_buf)) != cudaSuccess) {
            // 打印真实显存状态，而不是只报一句失败
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            int cur = -1;
            cudaGetDevice(&cur);
            if (error) {
                *error = "cudaMalloc weights 失败: want=" +
                         std::to_string(want_buf >> 20) + " MiB, free=" +
                         std::to_string(fr >> 20) + " MiB, dev=" +
                         std::to_string(cur) + "(want " +
                         std::to_string(device_) + ")";
            }
            return false;
        }
        cap_w_ = want_buf;
    }

    // 所有搬运与 kernel 都提交到 matvec_stream，靠流的 FIFO 保证顺序。
    //
    // 原来这里用 cudaMemcpy（默认流）+ gemv（matvec_stream），
    // 两条流之间没有同步：cudaMemcpy 返回只代表自己拷完，
    // 不代表 GEMV 已读完上一份权重。
    // 实测 20 次里 3 次算出错误 logit（13.34 -> 15.54）。
    cudaStream_t const st = matvec_stream();
    if (st == nullptr) {
        if (error) *error = "matvec_stream 为空";
        return false;
    }
    cudaMemcpyAsync(d_x_, x, static_cast<size_t>(dim) * sizeof(float),
                    cudaMemcpyHostToDevice, st);

    const int64_t rb_g = gate.row_bytes();
    const int64_t rb_u = up.row_bytes();
    const int64_t rb_d = down.row_bytes();
    const int32_t rpe_g = static_cast<int32_t>(gate.n_out / n_experts);
    const int32_t rpe_u = static_cast<int32_t>(up.n_out / n_experts);
    const int32_t rpe_d = static_cast<int32_t>(down.n_out / n_experts);

    const uint8_t* g_src = gate.data + static_cast<int64_t>(expert) * rpe_g * rb_g;
    const uint8_t* u_src = up.data + static_cast<int64_t>(expert) * rpe_u * rb_u;
    const uint8_t* d_src = down.data + static_cast<int64_t>(expert) * rpe_d * rb_d;

    // ---- 分阶段计时（DSV41_ES_PROF=1）----
    struct EsProf {
        double h2d_w = 0, gemv = 0, sync = 0, d2h = 0, swiglu = 0, other = 0;
        int32_t n = 0;
        ~EsProf() {}
        void report(const char* tag) {
            if (n <= 0) return;
            const double tot = h2d_w + gemv + sync + d2h + swiglu + other;
            std::fprintf(stderr,
                         "[ES-PROF] %s n=%d 总=%.1fms 每专家=%.3fms\n"
                         "           h2d_w=%.3f(%4.0f%%) gemv=%.3f(%4.0f%%) "
                         "sync=%.3f(%4.0f%%) d2h=%.3f(%.0f%%) "
                         "swiglu=%.3f(%.0f%%) other=%.3f(%.0f%%)\n",
                         tag, n, tot, tot / n, h2d_w / n,
                         100.0 * h2d_w / tot, gemv / n, 100.0 * gemv / tot,
                         sync / n, 100.0 * sync / tot, d2h / n,
                         100.0 * d2h / tot, swiglu / n, 100.0 * swiglu / tot,
                         other / n, 100.0 * other / tot);
            h2d_w = gemv = sync = d2h = swiglu = other = 0;
            n = 0;
        }
    };
    static EsProf s_prof;
    static const bool kProf = (std::getenv("DSV41_ES_PROF") != nullptr);
    const auto _tp0 = std::chrono::steady_clock::now();
    // 本次调用各阶段耗时快照（用于算 other）
    const double _snap_h2d = s_prof.h2d_w;
    const double _snap_gemv = s_prof.gemv;
    const double _snap_sync = s_prof.sync;
    const double _snap_d2h = s_prof.d2h;
    const double _snap_sw = s_prof.swiglu;
    auto el = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t).count();
    };

    // 按张量类型选 kernel：IQ1_S 与 IQ2_XXS 的块布局不同
    // tag: 0=gate, 1=up, 2=down（常驻池按张量索引）
    int32_t tag_counter = 0;
    auto run_gemv = [&](const uint8_t* src, int64_t bytes, int32_t n_rows,
                        const float* dx, float* dy, int32_t n_cols,
                        int32_t type_id) -> bool {
        const int32_t tag = tag_counter++;

        // 先尝试常驻池：命中就跳过 H2D
        const void* wptr = nullptr;
        bool resident_hit = false;
        if (resident_ != nullptr && layer_ >= 0) {
            ++stats_.resident_lookups;
            if (const void* p = resident_->peek(layer_, expert, tag)) {
                wptr = p;
                resident_hit = true;
                ++stats_.resident_hits;
            } else {
                wptr = resident_->ensure_resident(layer_, expert, tag, src,
                                                  bytes, nullptr);
            }
        }

        if (!resident_hit) {
            if (wptr == nullptr) {
                // 常驻池放不下（或未启用），退回临时缓冲。
                //
                // 单块 d_w_ 是安全的：所有搬运和 kernel 都在同一条流 st 上，
                // 流内严格串行，下一次 H2D 必然排在本次 GEMV 之后。
                void* dst = d_w_;
                if (dst == nullptr) return false;
                // A/B：DSV41_SKIP_W_H2D=1 时跳过权重搬运。
                //
                // 输出必然错误（GEMV 读的是上一份残留权重），但**耗时是有效的**：
                // 用它定量「权重 H2D 到底占多少」。这是唯一能绕开
                // 分段计时不确定性、直接看端到端差异的办法。
                static const bool kSkipWH2D =
                    (std::getenv("DSV41_SKIP_W_H2D") != nullptr);
                if (!kSkipWH2D) {
                    const auto _th = std::chrono::steady_clock::now();
                    cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes),
                                    cudaMemcpyHostToDevice, st);
                    if (kProf) s_prof.h2d_w += el(_th);
                }
                wptr = dst;
            }
        }
        const void* use = wptr;
        const auto _tg = std::chrono::steady_clock::now();
        const bool gok = es_gemv_dispatch(type_id, use, dx, dy, n_rows,
                                          n_cols, matvec_stream());
        if (kProf) s_prof.gemv += el(_tg);
        return gok;
    };

    // gate writes to its own buffer so the up GEMV can be queued right
    // behind it. Sharing d_y_ forces a D2H between the two, and every
    // synchronise point page-faults the next tensor's mmap region
    // (measured 6.48 ms cold vs 1.32 ms warm per block).
    float* const gate_out = (d_g_ != nullptr) ? static_cast<float*>(d_g_)
                                              : static_cast<float*>(d_y_);
    if (!run_gemv(g_src, gb, rpe_g, static_cast<const float*>(d_x_),
                  gate_out, dim, gate.type_id)) {
        if (error) *error = "gemv gate failed";
        return false;
    }


    // up
    if (!run_gemv(u_src, ub, rpe_u, static_cast<const float*>(d_x_),
                  static_cast<float*>(d_y_), dim, up.type_id)) {
        if (error) *error = "gemv up 失败";
        return false;
    }
    // D2H must wait for matvec_stream.
    //
    // run_gemv submits the GEMV kernel to matvec_stream, but a
    // plain cudaMemcpy only orders against the default stream.
    // Without this sync the copy reads d_y_/d_out_ before the
    // kernel finished -- logits then differ run to run.
    // 等 gate/up 两个 GEMV 出结果。
    //
    // 所有搬运和 kernel 都在 st 上，所以这里 sync st 就够了，
    // 不需要 cudaDeviceSynchronize（那会等无关工作）。
    {
        const auto _ts = std::chrono::steady_clock::now();
        const cudaError_t _e = cudaStreamSynchronize(st);
        if (kProf) s_prof.sync += el(_ts);
        if (_e != cudaSuccess) {
            if (error) *error = "同步 up 流失败";
            return false;
        }
    }
    // D2H 也要走 st，保证看到上面的 kernel 结果。
    const auto _td = std::chrono::steady_clock::now();
    cudaMemcpyAsync(host_gate_.data(), gate_out,
                    static_cast<size_t>(inter) * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(host_up_.data(), d_y_,
                    static_cast<size_t>(inter) * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    // 拷回 host 是异步提交，必须等它完成才能读 host_gate_/host_up_
    {
        const auto _ts = std::chrono::steady_clock::now();
        const cudaError_t _e = cudaStreamSynchronize(st);
        if (kProf) s_prof.sync += el(_ts);
        if (_e != cudaSuccess) {
            if (error) *error = "同步 D2H 失败";
            return false;
        }
    }

    // SwiGLU 在 CPU 上做（inter=2304，几微秒）
    const auto _tsw = std::chrono::steady_clock::now();
    swiglu(host_gate_.data(), host_up_.data(), host_act_.data(), inter, limit);
    if (kProf) s_prof.swiglu += el(_tsw);

    // down：输入 act（inter 维），输出 dim 维
    cudaMemcpyAsync(d_y_, host_act_.data(),
                    static_cast<size_t>(inter) * sizeof(float),
                    cudaMemcpyHostToDevice, st);
    if (!run_gemv(d_src, db, rpe_d, static_cast<const float*>(d_y_),
                  static_cast<float*>(d_out_), inter, down.type_id)) {
        if (error) *error = "gemv down 失败";
        return false;
    }
    // D2H must wait for matvec_stream.
    //
    // run_gemv submits the GEMV kernel to matvec_stream, but a
    // plain cudaMemcpy only orders against the default stream.
    // Without this sync the copy reads d_y_/d_out_ before the
    // kernel finished -- logits then differ run to run.
    {
        const auto _ts = std::chrono::steady_clock::now();
        const cudaError_t _e = cudaStreamSynchronize(st);
        if (kProf) s_prof.sync += el(_ts);
        if (_e != cudaSuccess) {
            if (error) *error = "同步 down 流失败";
            return false;
        }
    }
    if (kProf) s_prof.d2h += el(_td);
    cudaMemcpyAsync(out, d_out_, static_cast<size_t>(dim) * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    {
        const auto _ts = std::chrono::steady_clock::now();
        const cudaError_t _e = cudaStreamSynchronize(st);
        if (kProf) s_prof.sync += el(_ts);
        if (_e != cudaSuccess) {
            if (error) *error = "同步 out D2H 失败";
            return false;
        }
    }

    // No cudaDeviceSynchronize here.
    //
    // Everything this function issues lives on matvec_stream, and the D2H
    // above already synchronised that stream. A device-wide sync per expert
    // (240 per token) also waits on unrelated work and showed up as pure
    // overhead once the gate/up copies were merged.
    stats_.bytes_moved += gb + ub + db;

    if (kProf) {
        const double total = el(_tp0);
        const double ph = (s_prof.h2d_w - _snap_h2d) +
                          (s_prof.gemv - _snap_gemv) +
                          (s_prof.sync - _snap_sync) +
                          (s_prof.d2h - _snap_d2h) +
                          (s_prof.swiglu - _snap_sw);
        if (total > ph) s_prof.other += total - ph;
        ++s_prof.n;
        if (s_prof.n >= 40) s_prof.report("40 experts");
    }
    return true;
#else
    (void)gate; (void)up; (void)down; (void)expert; (void)x; (void)out;
    (void)dim; (void)inter; (void)limit; (void)n_experts; (void)error;
    return false;
#endif
}

bool ExpertStream::forward_cpu(const QuantWeight& gate, const QuantWeight& up,
                               const QuantWeight& down, int32_t expert,
                               const float* x, float* out, int32_t dim,
                               int32_t inter, float limit, int32_t n_experts,
                               std::string* error) {
    // 复用 MoE 的 expert_forward：先切出单专家视图
    auto slice = [&](const QuantWeight& src, QuantWeight* dst) -> bool {
        const int64_t rpe = src.n_out / n_experts;
        const int64_t rb = src.row_bytes();
        if (rb <= 0) return false;
        dst->type_id = src.type_id;
        dst->n_in = src.n_in;
        dst->n_out = rpe;
        dst->data = src.data + static_cast<int64_t>(expert) * rpe * rb;
        dst->gpu = nullptr;
        return true;
    };

    ExpertWeights ew;
    if (!slice(gate, &ew.gate) || !slice(up, &ew.up) ||
        !slice(down, &ew.down)) {
        if (error) *error = "专家切片失败";
        return false;
    }

    MoeParams p;
    p.dim = dim;
    p.inter_dim = inter;
    p.swiglu_limit = limit;

    MoeWorkspace ws;
    ws.reserve(p);

    if (row_scratch_.size() < static_cast<size_t>(std::max(dim, inter))) {
        row_scratch_.assign(static_cast<size_t>(std::max(dim, inter)), 0.0f);
    }

    // expert_forward 需要 gate_out/up_out/act，直接借用 workspace
    if (!matvec_quant(ew.gate, x, ws.gate_out.data(), &row_scratch_)) {
        if (error) *error = "gate matvec 失败";
        return false;
    }
    if (!matvec_quant(ew.up, x, ws.up_out.data(), &row_scratch_)) {
        if (error) *error = "up matvec 失败";
        return false;
    }
    swiglu(ws.gate_out.data(), ws.up_out.data(), ws.act.data(), inter, limit);
    if (!matvec_quant(ew.down, ws.act.data(), out, &row_scratch_)) {
        if (error) *error = "down matvec 失败";
        return false;
    }

    return true;
}

// ============================================================================
// forward_batch —— 一次算 n 个专家，全部入队同一条流，末尾只同步一次
//
// 这样做的收益（实测依据 DSV41_STAGE_PROF）：
//   原来 moe_experts = 2061 ms/token（240 专家 x 8.6 ms），
//   而每 token 的专家权重只有 1.7 GiB，按 PCIe 5.6 GB/s 只要 304 ms。
//   6.8 倍浪费主要来自：
//     a) 每专家 4 次流同步（960 次/token）
//     b) gate/up 结果 D2H 到 CPU 做 swiglu，再 H2D 回去
//     c) 每专家一次 D2H 做加权累加
//   这里把 b、c 全搬到 GPU，a 减到每层一次。
// ============================================================================

// ---------------------------------------------------------------------------
// S2：一个专家 × 一批 token
//
// 并集调度对每个专家调用一次（而不是每个 token 一次）。权重只 acquire 一次。
// ---------------------------------------------------------------------------
bool ExpertStream::forward_multi_x(const QuantWeight& gate,
                                   const QuantWeight& up,
                                   const QuantWeight& down, int32_t expert,
                                   const float* d_x_all, int32_t x_stride,
                                   const int32_t* tok, const float* wts,
                                   int32_t n_tok, float* d_out_all,
                                   int32_t out_stride, int32_t dim,
                                   int32_t inter, float limit,
                                   int32_t n_experts, std::string* error) {
    if (n_tok <= 0) return true;
    if (d_x_all == nullptr || d_out_all == nullptr || tok == nullptr ||
        wts == nullptr) {
        if (error) *error = "forward_multi_x: 空指针";
        return false;
    }
    if (expert < 0 || expert >= n_experts) {
        if (error) *error = "forward_multi_x: 专家下标越界";
        return false;
    }
    if (mover_ == nullptr) {
        if (error) *error = "forward_multi_x: 未就绪";
        return false;
    }
    // 一开始就把设备切到本流所在的卡。
    //
    // 之前没设：下面的 cudaMalloc 会落在「当前设备」上，而池/流可能在另一张卡，
    // 于是缓冲在 A 卡、被 B 卡的流使用 -> 非法内存访问。
    // 症状很间接：表面报 ResidentPool: H2D 失败，之后整个上下文被污染。
    if (cudaSetDevice(device_) != cudaSuccess) {
        if (error) *error = "forward_multi_x: cudaSetDevice 失败";
        return false;
    }
    // 设备一致性：ensure_resident 会 cudaSetDevice(池的设备)，然后在这个 device
    // 上用它自己挑的流；而下面的计算用的是本流的 matvec_stream()（绑定 device_）。
    // 两者不一致 -> H2D 报错。这里先查清楚。
    if (resident_ != nullptr && resident_->device() != device_) {
        if (error) {
            *error = std::string("forward_multi_x: 池设备(") +
                     std::to_string(resident_->device()) + ") != 流设备(" +
                     std::to_string(device_) + ")";
        }
        return false;
    }

    const int64_t rpe_g = gate.n_out / n_experts;
    const int64_t rpe_u = up.n_out / n_experts;
    const int64_t rpe_d = down.n_out / n_experts;
    const int64_t gb = rpe_g * gate.row_bytes();
    const int64_t ub = rpe_u * up.row_bytes();
    const int64_t db = rpe_d * down.row_bytes();
    if (gb <= 0 || ub <= 0 || db <= 0) {
        if (error) *error = "forward_multi_x: 权重尺寸为 0";
        return false;
    }
    const uint8_t* src[3] = {
        gate.data + static_cast<int64_t>(expert) * gb,
        up.data + static_cast<int64_t>(expert) * ub,
        down.data + static_cast<int64_t>(expert) * db};
    const int64_t bytes[3] = {gb, ub, db};

    // ---- 权重只装一次（这是 S2 的全部收益）----
    //
    // 分段计时（DSV41_ES_PROF=1）：
    //   load = peek/ensure_resident（含 H2D 装载）
    //   comp = 逐 token 的 gemv/swiglu/axpy 循环
    // 用来判断 moe.experts 的 600~780 ms（n=200）是「搬」还是「算」。
    static const bool kEsProf = std::getenv("DSV41_ES_PROF") != nullptr;
    const auto _es_t0 = std::chrono::steady_clock::now();
    cudaStream_t st = matvec_stream();
    const void* wp[3] = {nullptr, nullptr, nullptr};
    for (int32_t tag = 0; tag < 3; ++tag) {
        const void* ptr = nullptr;
        if (resident_ != nullptr && layer_ >= 0) {
            ++stats_.resident_lookups;
            if (const void* p = resident_->peek(layer_, expert, tag)) {
                ptr = p;
                ++stats_.resident_hits;
            } else {
                std::string rerr;
                // 显式传本流的 matvec_stream()。
                // 传 nullptr 会回落到池的 load_stream_，那可能是池初始化时设的、
                // 后来已被销毁的流 —— 实测报 "ResidentPool: H2D 失败"。
                ptr = resident_->ensure_resident(
                    layer_, expert, tag, src[tag], bytes[tag], &rerr,
                    static_cast<void*>(matvec_stream()));
                if (ptr == nullptr && error != nullptr) {
                    *error = "forward_multi_x: ensure_resident 失败: " +
                             (rerr.empty() ? "(无错误信息)" : rerr);
                    return false;
                }
            }
        }
        if (ptr == nullptr) {
            // 池放不下：三块共用 d_w_ 会互相覆盖，这里不做临时缓冲兜底，
            // 直接让调用方回退逐 token 路径。
            if (error) {
                *error = std::string("forward_multi_x: 权重未常驻 [resident=") +
                         (resident_ ? "ok" : "null") + " layer=" +
                         std::to_string(layer_) + " tag=" +
                         std::to_string(tag) + " expert=" +
                         std::to_string(expert) + " bytes=" +
                         std::to_string(bytes[tag]) + "]";
            }
            return false;
        }
        wp[tag] = ptr;
    }
    const auto _es_t1 = std::chrono::steady_clock::now();

    // ---- 工作缓冲：本路径自己保证分配 ----
    //
    // forward() 只在它的 GPU 路径里分配 d_act_，走 CPU 回退时 d_act_ 仍是 null，
    // 于是这里 swiglu 拿到空指针（实测 invalid argument / d_act=null）。
    auto ensure_buf = [](void** pp, int64_t bytes) -> bool {
        if (*pp != nullptr) return true;
        if (cudaMalloc(pp, static_cast<size_t>(bytes)) != cudaSuccess) {
            *pp = nullptr;
            return false;
        }
        return true;
    };
    const int64_t wide = static_cast<int64_t>(dim > inter ? dim : inter);
    if (!ensure_buf(&d_g_, wide * 4) || !ensure_buf(&d_y_, wide * 4) ||
        !ensure_buf(&d_act_, static_cast<int64_t>(inter) * 4) ||
        !ensure_buf(&d_out_, static_cast<int64_t>(dim) * 4)) {
        if (error) *error = "forward_multi_x: 工作缓冲分配失败";
        return false;
    }

    // ---- 逐 token 算（权重已在显存）----
    for (int32_t i = 0; i < n_tok; ++i) {
        const int32_t ti = tok[i];
        // 只查负数：n_tok 是**本任务用到的 token 数**，不是批大小；
        // tok[] 里存的是批内下标，可以 >= n_tok（例如某专家只被 1 个
        // token 用到，但那个 token 在批里是第 5 个）。
        // 批大小由调用方保证（它自己的 d_x_all/d_out_all 就按那个尺寸分配）。
        if (ti < 0) {
            if (error) *error = "forward_multi_x: token 下标为负";
            return false;
        }
        const float* dx = d_x_all + static_cast<int64_t>(ti) * x_stride;
        if (!es_gemv_dispatch(gate.type_id, wp[0], dx,
                              static_cast<float*>(d_g_), rpe_g, dim, st)) {
            if (error) *error = "forward_multi_x: gemv gate 失败";
            return false;
        }
        if (!es_gemv_dispatch(up.type_id, wp[1], dx,
                              static_cast<float*>(d_y_), rpe_u, dim, st)) {
            if (error) *error = "forward_multi_x: gemv up 失败";
            return false;
        }
        {
            const cudaError_t se = cuda::swiglu_f32(
                static_cast<const float*>(d_g_), static_cast<const float*>(d_y_),
                static_cast<float*>(d_act_), inter, limit, st);
            if (se != cudaSuccess) {
                if (error) {
                    *error = std::string("forward_multi_x: swiglu 失败: ") +
                             cudaGetErrorString(se) + " [d_g=" +
                             (d_g_ ? "ok" : "null") + " d_y=" +
                             (d_y_ ? "ok" : "null") + " d_act=" +
                             (d_act_ ? "ok" : "null") + " inter=" +
                             std::to_string(inter) + "]";
                }
                return false;
            }
        }
        if (!es_gemv_dispatch(down.type_id, wp[2],
                              static_cast<const float*>(d_act_),
                              static_cast<float*>(d_out_), rpe_d, inter, st)) {
            if (error) *error = "forward_multi_x: gemv down 失败";
            return false;
        }
        if (cuda::axpy_acc_f32(d_out_all + static_cast<int64_t>(ti) * out_stride,
                               static_cast<const float*>(d_out_), wts[i], dim,
                               st) != cudaSuccess) {
            if (error) *error = "forward_multi_x: axpy 失败";
            return false;
        }
    }
    const auto _es_t2 = std::chrono::steady_clock::now();
    if (kEsProf) {
        static double acc_load = 0.0, acc_comp = 0.0;
        static long long calls = 0, toks = 0;
        acc_load += std::chrono::duration<double, std::milli>(_es_t1 - _es_t0).count();
        acc_comp += std::chrono::duration<double, std::milli>(_es_t2 - _es_t1).count();
        ++calls;
        toks += n_tok;
        if (calls % 500 == 0) {
            std::fprintf(stderr,
                         "[ESPROF] calls=%lld toks=%lld | load %.0f ms comp %.0f ms"
                         " (load %.0f%%)\n",
                         calls, toks, acc_load, acc_comp,
                         100.0 * acc_load / (acc_load + acc_comp + 1e-9));
            std::fflush(stderr);
        }
    }
    stats_.bytes_moved += (gb + ub + db);
    return true;
}

bool ExpertStream::forward_batch(const QuantWeight& gate,
                                 const QuantWeight& up,
                                 const QuantWeight& down,
                                 const int32_t* experts, const float* weights,
                                 int32_t n, const float* x, float* y,
                                 int32_t dim, int32_t inter, float limit,
                                 int32_t n_experts, std::string* error) {
    { static int c0 = 0; if (c0 < 4) { std::fprintf(stderr,
        "[FBCK] enter n=%d dev=%d\n", n, device_); ++c0; } }
    if (n <= 0) return true;
    if (!gate.valid() || !up.valid() || !down.valid() || experts == nullptr ||
        weights == nullptr || x == nullptr || y == nullptr) {
        if (error) *error = "forward_batch: 参数无效 (valid=" +
                            std::to_string(gate.valid()) +
                            std::to_string(up.valid()) +
                            std::to_string(down.valid()) + " ptrs=" +
                            std::to_string(experts != nullptr) +
                            std::to_string(weights != nullptr) +
                            std::to_string(x != nullptr) +
                            std::to_string(y != nullptr) + ")";
        if (error && error->empty()) *error = "fb_tag_588";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #1\n"); ++cf; } return false; }
    }
    // 必须先把当前线程绑到本流自己的设备：forward_batch 里没有任何
    // 设备切换，若调用方在另一张卡上，cudaMalloc/stream 都会落到错的设备。
    {
        const cudaError_t de = cudaSetDevice(device_);
        if (de != cudaSuccess) {
            if (error) *error = std::string("forward_batch cudaSetDevice: ") +
                                cudaGetErrorString(de);
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #2\n"); ++cf; } return false; }
        }
    }

    cudaStream_t const st = matvec_stream();
    if (st == nullptr) {
        if (error) *error = "forward_batch: matvec_stream() 为空";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #3\n"); ++cf; } return false; }
    }

    const int32_t n_in_g = static_cast<int32_t>(gate.n_in);
    const int32_t n_in_u = static_cast<int32_t>(up.n_in);
    const int32_t n_in_d = static_cast<int32_t>(down.n_in);
    if (n_in_g != dim || n_in_u != dim || n_in_d != inter) {
        if (error) *error = "forward_batch: 维度不匹配 (g " +
                            std::to_string(n_in_g) + " u " +
                            std::to_string(n_in_u) + " d " +
                            std::to_string(n_in_d) + " vs dim " +
                            std::to_string(dim) + " inter " +
                            std::to_string(inter) + ")";
        if (error && error->empty()) *error = "fb_tag_617";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #4\n"); ++cf; } return false; }
    }

    const int64_t rb_g = gate.row_bytes();
    const int64_t rb_u = up.row_bytes();
    const int64_t rb_d = down.row_bytes();
    const int32_t rpe_g = static_cast<int32_t>(gate.n_out / n_experts);
    const int32_t rpe_u = static_cast<int32_t>(up.n_out / n_experts);
    const int32_t rpe_d = static_cast<int32_t>(down.n_out / n_experts);

    const int64_t gb = rpe_g * rb_g;
    const int64_t ub = rpe_u * rb_u;
    const int64_t db = rpe_d * rb_d;
    const int64_t want_w = std::max({gb, ub, db});
    const int64_t want_io =
        std::max<int64_t>({dim, inter, rpe_g, rpe_d}) * sizeof(float);

    // ---- 分配 / 复用缓冲 ----
    if (cap_w_ < want_w) {
        if (d_w_ != nullptr) cudaFree(d_w_);
        d_w_ = nullptr;
        if (cudaMalloc(&d_w_, static_cast<size_t>(want_w)) != cudaSuccess) {
            if (error) *error = "forward_batch: cudaMalloc 权重缓冲失败";
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #5\n"); ++cf; } return false; }
        }
        cap_w_ = want_w;
    }
    const int64_t io_need = static_cast<int64_t>(std::max(dim, inter)) * 4;
    const int64_t io_cur = static_cast<int64_t>(cap_io_) * 4;
    // 容量够也必须检查指针非空。
    //
    // cap_io_ 会被串行 forward() 设上，而 forward() 只分配
    // d_x_/d_y_/d_g_/d_out_/d_act_，不分配 d_acc_（那是 forward_batch 专用
    // 的累加缓冲）。只看 cap_io_ 会让 forward_batch 跳过分配，acc 保持
    // nullptr，zero_f32(nullptr, ...) 返回 cudaErrorInvalidValue
    // （字符串 "invalid argument"），看着像 kernel 启动失败，实际是空指针。
    if (io_cur < io_need || d_x_ == nullptr || d_y_ == nullptr ||
        d_g_ == nullptr || d_out_ == nullptr || d_acc_ == nullptr ||
        d_act_ == nullptr) {
        if (d_x_ != nullptr) cudaFree(d_x_);
        if (d_y_ != nullptr) cudaFree(d_y_);
        if (d_g_ != nullptr) cudaFree(d_g_);
        if (d_out_ != nullptr) cudaFree(d_out_);
        if (d_acc_ != nullptr) cudaFree(d_acc_);
        if (d_act_ != nullptr) cudaFree(d_act_);
        d_x_ = d_y_ = d_g_ = d_out_ = d_acc_ = d_act_ = nullptr;
        const size_t bytes = static_cast<size_t>(io_need);
        if (cudaMalloc(&d_x_, bytes) != cudaSuccess ||
            cudaMalloc(&d_y_, bytes) != cudaSuccess ||
            cudaMalloc(&d_g_, bytes) != cudaSuccess ||
            cudaMalloc(&d_out_, bytes) != cudaSuccess ||
            cudaMalloc(&d_acc_, bytes) != cudaSuccess ||
            cudaMalloc(&d_act_, bytes) != cudaSuccess) {
            if (error) *error = "forward_batch: cudaMalloc IO 缓冲失败";
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #6\n"); ++cf; } return false; }
        }
        cap_io_ = static_cast<int32_t>(std::max(dim, inter));
    }
    (void)want_io;

    float* acc = static_cast<float*>(d_acc_);
    float* act = static_cast<float*>(d_act_);
    float* dg = static_cast<float*>(d_g_);
    float* dy = static_cast<float*>(d_y_);
    float* dout = static_cast<float*>(d_out_);

    // 输出清零 + 输入上传：都排在流首，后续 kernel 隐式等待
    { const cudaError_t _z = cuda::zero_f32(acc, dim, st);
      if (_z != cudaSuccess) {
        static int cf = 0;
        int _dn = -1; cudaGetDevice(&_dn);
        if (cf < 8) { std::fprintf(stderr,
            "[FBCK] z7 失败: %s (dim=%d dev_now=%d use_dev=%d)\n",
            cudaGetErrorString(_z), dim, _dn, device_); ++cf; }
        if (error) *error = std::string("zero_f32: ") + cudaGetErrorString(_z);
        return false; } }
    if (cudaMemcpyAsync(d_x_, x, static_cast<size_t>(dim) * sizeof(float),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_678";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #8\n"); ++cf; } return false; }
    }

    // ========================================================================
    // 【常驻池 + 预取】流水线
    //
    // 上面那条快路径处理「没有池」的情况（本地 ping-pong 槽）。
    // 这条处理「有池」的情况：热专家完全命中、不碰 PCIe；只有 miss 才 H2D，
    // 而 miss 的 H2D 走**独立的拷贝流**，并且把 k+1 的装载提前到 k 的计算之前
    // —— 于是 26% 的 miss 传输和计算重叠，不再是串行等待。
    //
    // 关键前提：resident_->set_load_stream(copy) 必须先设好（本块内设）。
    // DSV41_NO_POOL_PIPE=1 可关。
    // ========================================================================
    // ★ 默认关闭（opt-in）。原因：set_load_stream 是**池级**状态，而共享专家
    // 走的是 gpu_swiglu_ffn → matvec_stream() 那条路，它假设权重的 H2D 和
    // 自己同流。把池的加载流换成拷贝流后，共享专家会在 st 上读一个还在
    // 拷贝流里没传完的权重 -> 非法访问 -> 上下文污染 -> 共享专家掉 CPU
    // （实测 shared 从 18 ms 变 1411 ms，整 token 12.29 s）。
    //
    // 要真正让池的 miss 和计算重叠，必须**按调用点**指定流，而不是改池的
    // 全局状态。默认开启；DSV41_NO_POOL_PIPE=1 可关。
    // n 的下限可配：DSV41_POOL_PIPE_N1=1 时 n==1 也走这条流水线。
    // 动机：n==1 + 串行路径实测 0.918 s，n==2 + 本流水线 1.14 s，
    // 而 n==2 强制串行 1.51 s —— 说明本流水线是有用的，是 n=2 的代价更大。
    // 所以试「认领粒度仍是 1（负载均衡不变）+ 拷贝走独立流」。
    static const int32_t kPipeMinN = [] {
        const char* v = std::getenv("DSV41_POOL_PIPE_N1");
        return (v != nullptr && v[0] != '0' && v[0] != '\0') ? 1 : 2;
    }();
    if (resident_ != nullptr && layer_ >= 0 && n >= kPipeMinN &&
        std::getenv("DSV41_NO_POOL_PIPE") == nullptr &&
        ([&](){ static int _d=0; if(_d<2){ std::fprintf(stderr,
             "[ESPATH] layer=%d 走【池预取流水线】n=%d\n", layer_, n); ++_d; } return true; })() &&
        // 用 type_ok() 而不是硬编码 19/16。
        // 原来只认 IQ1_S(19) / IQ2_XXS(16)，但 type_ok() 早就接受
        // 17(IQ2_XS) / 22(IQ2_S) / 18(IQ3_XXS)。这套 GSQ 权重里 44/120 个
        // 专家张量是 17/22/18 -> 含这些类型的层直接掉回串行路径
        // （实测串行 16.5 ms/专家 = 0.53 GB/s，流水线只要 ~4 ms/专家）。
        type_ok(gate.type_id) && type_ok(up.type_id) && type_ok(down.type_id)) {
        struct PPState {
            cudaStream_t copy = nullptr;
            cudaEvent_t ev_load[2] = {nullptr, nullptr};
        };
        static PPState g_pp[16];
        PPState& Q = g_pp[(device_ >= 0 && device_ < 16) ? device_ : 0];
        bool q_ok = true;
        if (Q.copy == nullptr) {
            if (cudaStreamCreateWithFlags(&Q.copy, cudaStreamNonBlocking) !=
                cudaSuccess) {
                q_ok = false;
            }
        }
        if (q_ok) {
            for (int b = 0; b < 2; ++b) {
                if (Q.ev_load[b] == nullptr &&
                    cudaEventCreateWithFlags(&Q.ev_load[b],
                                             cudaEventDisableTiming) !=
                        cudaSuccess) {
                    q_ok = false;
                }
            }
        }
        if (q_ok) {
            // ★ 按调用点传流，**不改池的全局状态**。
            // 池还被共享专家（gpu_swiglu_ffn）用着，它要求与自己同流；
            // 如果给池设全局拷贝流，共享专家会读到没传完的缓冲 -> 非法访问。
            // 实测过：整 token 1.1s -> 12.3s（commit c1ed288）。

            const void* wp[2][3] = {{nullptr, nullptr, nullptr},
                                    {nullptr, nullptr, nullptr}};

            // 装一个专家的三块权重（命中直接返回池指针，miss 则在拷贝流上 H2D）
            auto load = [&](int32_t k, int buf) -> bool {
                const int32_t eid = experts[k];
                const uint8_t* s[3] = {
                    gate.data + static_cast<int64_t>(eid) * rpe_g * rb_g,
                    up.data + static_cast<int64_t>(eid) * rpe_u * rb_u,
                    down.data + static_cast<int64_t>(eid) * rpe_d * rb_d};
                const int64_t sz[3] = {gb, ub, db};
                for (int t = 0; t < 3; ++t) {
                    const void* p = resident_->ensure_resident(
                        layer_, eid, t, s[t], sz[t], nullptr,
                        static_cast<void*>(Q.copy));
                    if (p == nullptr) { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #9\n"); ++cf; } return false; }
                    wp[buf][t] = p;
                }
                return cudaEventRecord(Q.ev_load[buf], Q.copy) == cudaSuccess;
            };

            auto compute2 = [&](int32_t k, int buf) -> bool {
                const float ww = weights[k];
                if (cudaStreamWaitEvent(st, Q.ev_load[buf]) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_758";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #10\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(gate.type_id, wp[buf][0],
                                      static_cast<const float*>(d_x_),
                                      dg, rpe_g, n_in_g, st)) {
        if (error && error->empty()) *error = "fb_tag_773";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #12\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(up.type_id, wp[buf][1],
                                      static_cast<const float*>(d_x_),
                                      dy, rpe_u, n_in_u, st)) {
        if (error && error->empty()) *error = "fb_tag_788";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #14\n"); ++cf; } return false; }
                }
                if (cuda::swiglu_f32(dg, dy, act, inter, limit, st) !=
                    cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_792";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #15\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(down.type_id, wp[buf][2], act,
                                      dout, rpe_d, n_in_d, st)) {
        if (error && error->empty()) *error = "fb_tag_806";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #17\n"); ++cf; } return false; }
                }
                if (cuda::axpy_acc_f32(acc, dout, ww, dim, st) != cudaSuccess) {
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #18\n"); ++cf; } return false; }
                }
                stats_.bytes_moved += gb + ub + db;
                return true;
            };

            bool ok = load(0, 0);
            for (int32_t k = 0; ok && k < n; ++k) {
                const int cur = k & 1;
                if (k + 1 < n) {
                    if (!load(k + 1, (k + 1) & 1)) {
                        ok = false;
                        break;
                    }
                }
                if (!compute2(k, cur)) {
                    ok = false;
                    break;
                }
            }
            if (ok && cudaStreamSynchronize(st) == cudaSuccess &&
                cudaMemcpyAsync(y, acc,
                                static_cast<size_t>(dim) * sizeof(float),
                                cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                cudaStreamSynchronize(st) == cudaSuccess) {
                return true;
            }
            // 失败 -> 落到下面的串行路径
        }
    }

    // ========================================================================
    // 双缓冲流水线快路径
    //
    // 动机（实测）：moe_experts 675 ms / token，而 1.73 GiB 的 H2D 理论上只要
    // 1.73 / 5.6 = 304 ms、GEMV 只要 52 ms。差出来的三百多毫秒是**串行等待**：
    // 每进一个专家的权重都要等它到齐才能开算，算的时候 PCIe 在空转。
    //
    // 这里把流式区切两半：进 k 的同时算 k-1，时间变成 max(H2D, 计算)。
    // 两卡各自这样做（本函数是单设备视角，device_ 决定用哪张卡）。
    //
    // 只在没有常驻池时启用，便于和「池 + 串行」做 A/B。
    // DSV41_NO_PIPE=1 可关。
    // ========================================================================
    // DSV41_USE_SLOTS=1：即使有常驻池也走**纯流式 + 双缓冲流水线**
    // （池只在 peek 层面被忽略）。目的是验证「H2D 若能完全藏住，
    // 池的命中率就不值钱」—— 池的逐 miss 串行化是真成本。
    const bool force_slots = (std::getenv("DSV41_USE_SLOTS") != nullptr);
    // ★ 实测：双缓冲流水线比串行**慢 1.7 倍**，所以默认关闭。★
    //
    // diag_moe_bench（固定 6 专家、页全热、dev0 x16）：
    //   纯流式 + 串行    9.217 ms/次  4.50 GB/s
    //   纯流式 + 流水线 15.601 ms/次  2.66 GB/s   <- 负优化
    //   池命中          1.156 ms/次  （0.193 ms/专家，已接近 GEMV 理论 0.22）
    //
    // 原因推测：只有 2 个槽 + 每次 compute 前 cudaStreamWaitEvent，
    // 让拷贝流和计算流交替而不是重叠；而串行直接把 3 个张量排在同一流上，
    // 连续的 cudaMemcpyAsync 能跑满带宽。
    //
    // DSV41_USE_PIPE=1 可以打开做实验。
    if ((resident_ == nullptr || force_slots) &&
        std::getenv("DSV41_NO_PIPE") == nullptr && n > 1 &&
        ([&](){ static int _d=0; if(_d<2){ std::fprintf(stderr,
             "[ESPATH] layer=%d 走【槽双缓冲流水线】n=%d resident=%d\n",
             layer_, n, (int)(resident_ != nullptr)); ++_d; } return true; })() &&
        // 用 type_ok() 而不是硬编码 19/16。
        // 原来只认 IQ1_S(19) / IQ2_XXS(16)，但 type_ok() 早就接受
        // 17(IQ2_XS) / 22(IQ2_S) / 18(IQ3_XXS)。这套 GSQ 权重里 44/120 个
        // 专家张量是 17/22/18 -> 含这些类型的层直接掉回串行路径
        // （实测串行 16.5 ms/专家 = 0.53 GB/s，流水线只要 ~4 ms/专家）。
        type_ok(gate.type_id) && type_ok(up.type_id) && type_ok(down.type_id)) {
        struct PipeState {
            void* slot[2] = {nullptr, nullptr};
            int64_t cap = 0;
            cudaStream_t copy = nullptr;
            cudaEvent_t ev_h2d[2] = {nullptr, nullptr};
            cudaEvent_t ev_done[2] = {nullptr, nullptr};
        };
        static PipeState g_pipe[16];
        PipeState& P = g_pipe[(device_ >= 0 && device_ < 16) ? device_ : 0];
        const int64_t slot_need = gb + ub + db;

        bool alloc_ok = true;
        if (P.cap < slot_need) {
            for (int b = 0; b < 2; ++b) {
                if (P.slot[b] != nullptr) cudaFree(P.slot[b]);
                P.slot[b] = nullptr;
            }
            P.cap = 0;
            for (int b = 0; b < 2; ++b) {
                if (cudaMalloc(&P.slot[b], static_cast<size_t>(slot_need)) !=
                    cudaSuccess) {
                    alloc_ok = false;
                    break;
                }
            }
            if (alloc_ok) P.cap = slot_need;
        }
        if (alloc_ok && P.copy == nullptr) {
            if (cudaStreamCreateWithFlags(&P.copy, cudaStreamNonBlocking) !=
                cudaSuccess) {
                alloc_ok = false;
            }
        }
        if (alloc_ok) {
            for (int b = 0; b < 2; ++b) {
                if (P.ev_h2d[b] == nullptr &&
                    cudaEventCreateWithFlags(&P.ev_h2d[b],
                                             cudaEventDisableTiming) !=
                        cudaSuccess) {
                    alloc_ok = false;
                }
                if (P.ev_done[b] == nullptr &&
                    cudaEventCreateWithFlags(&P.ev_done[b],
                                             cudaEventDisableTiming) !=
                        cudaSuccess) {
                    alloc_ok = false;
                }
            }
        }

        if (alloc_ok) {
            // 把专家 k 的三块权重拷进槽 buf（gate | up | down 连续）
            auto issue_h2d = [&](int32_t k, int buf) -> bool {
                const int32_t eid = experts[k];
                uint8_t* p = static_cast<uint8_t*>(P.slot[buf]);
                const uint8_t* sg =
                    gate.data + static_cast<int64_t>(eid) * rpe_g * rb_g;
                const uint8_t* su =
                    up.data + static_cast<int64_t>(eid) * rpe_u * rb_u;
                const uint8_t* sd =
                    down.data + static_cast<int64_t>(eid) * rpe_d * rb_d;
                if (cudaMemcpyAsync(p, sg, static_cast<size_t>(gb),
                                    cudaMemcpyHostToDevice, P.copy) !=
                    cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_922";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #19\n"); ++cf; } return false; }
                }
                if (cudaMemcpyAsync(p + gb, su, static_cast<size_t>(ub),
                                    cudaMemcpyHostToDevice, P.copy) !=
                    cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_927";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #20\n"); ++cf; } return false; }
                }
                if (cudaMemcpyAsync(p + gb + ub, sd, static_cast<size_t>(db),
                                    cudaMemcpyHostToDevice, P.copy) !=
                    cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_932";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #21\n"); ++cf; } return false; }
                }
                return cudaEventRecord(P.ev_h2d[buf], P.copy) == cudaSuccess;
            };

            auto compute = [&](int32_t k, int buf) -> bool {
                const float ww = weights[k];
                const uint8_t* p = static_cast<const uint8_t*>(P.slot[buf]);
                if (cudaStreamWaitEvent(st, P.ev_h2d[buf]) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_941";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #22\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(gate.type_id, p,
                                      static_cast<const float*>(d_x_),
                                      dg, rpe_g, n_in_g, st)) {
        if (error && error->empty()) *error = "fb_tag_955";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #24\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(up.type_id, p + gb,
                                      static_cast<const float*>(d_x_),
                                      dy, rpe_u, n_in_u, st)) {
        if (error && error->empty()) *error = "fb_tag_971";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #26\n"); ++cf; } return false; }
                }
                if (cuda::swiglu_f32(dg, dy, act, inter, limit, st) !=
                    cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_975";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #27\n"); ++cf; } return false; }
                }
                if (!es_gemv_dispatch(down.type_id, p + gb + ub, act,
                                      dout, rpe_d, n_in_d, st)) {
        if (error && error->empty()) *error = "fb_tag_990";
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #29\n"); ++cf; } return false; }
                }
                if (cuda::axpy_acc_f32(acc, dout, ww, dim, st) != cudaSuccess) {
                    { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #30\n"); ++cf; } return false; }
                }
                return cudaEventRecord(P.ev_done[buf], st) == cudaSuccess;
            };

            bool ok = issue_h2d(0, 0);
            for (int32_t k = 0; ok && k < n; ++k) {
                const int cur = k & 1;
                if (k + 1 < n) {
                    const int nxt = (k + 1) & 1;
                    // 槽 nxt 上一次被专家 k-1 用着，等它算完再覆盖
                    if (k >= 1 &&
                        cudaStreamWaitEvent(P.copy, P.ev_done[nxt]) !=
                            cudaSuccess) {
                        ok = false;
                        break;
                    }
                    if (!issue_h2d(k + 1, nxt)) {
                        ok = false;
                        break;
                    }
                }
                if (!compute(k, cur)) {
                    ok = false;
                    break;
                }
                stats_.bytes_moved += gb + ub + db;
            }

            if (ok && cudaStreamSynchronize(st) == cudaSuccess &&
                cudaMemcpyAsync(y, acc,
                                static_cast<size_t>(dim) * sizeof(float),
                                cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                cudaStreamSynchronize(st) == cudaSuccess) {
                return true;
            }
            // 失败则落到下面的串行路径（串行路径会自己重算 acc）
        }
    }

    // ---- 消融开关 + 分项计时 ----
    //
    // moe_experts 实测 670 ms/token，但按常驻池命中率 73.8% 推算
    // H2D 只该有约 152 ms —— 有约 518 ms 没解释。
    //
    // 用消融法拆开（结果会错，只听时间）：
    //   DSV41_ES_NO_H2D=1   跳过池 miss 的 3 次 cudaMemcpyAsync
    //   DSV41_ES_NO_GEMV=1  跳过 3 次 GEMV（swiglu/axpy 照跑）
    //   DSV41_ES_PROF=1     每 40 层打印分项累计
    static const bool kNoH2D = (std::getenv("DSV41_ES_NO_H2D") != nullptr);
    static const bool kNoGemv = (std::getenv("DSV41_ES_NO_GEMV") != nullptr);
    static const bool kEsProf = (std::getenv("DSV41_ES_PROF") != nullptr);
    static double prof_lookup_ms = 0.0;   // ensure_resident 的 CPU 时间
    static double prof_h2d_ms = 0.0;      // H2D 的 CPU 入队时间（不是 GPU 时间）
    static double prof_launch_ms = 0.0;   // 所有 kernel 入队时间
    static int prof_experts = 0;
    static int prof_layers = 0;
    const auto _tk0 = std::chrono::steady_clock::now();

    { static int _d=0; if(_d<2){ std::fprintf(stderr, "[ESPATH] 走【串行循环】n=%d resident=%d\n", n, (int)(resident_ != nullptr)); ++_d; } }
    for (int32_t k = 0; k < n; ++k) {
        const int32_t eid = experts[k];
        if (eid < 0 || eid >= n_experts) {
            if (error) *error = "forward_batch: 专家编号越界";
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #31\n"); ++cf; } return false; }
        }
        const float ww = weights[k];

        // gate
        {
            const uint8_t* src =
                gate.data + static_cast<int64_t>(eid) * rpe_g * rb_g;
            // 先查常驻池：命中就直接用池里的显存指针，完全跳过 H2D
            const void* wp = nullptr;
            if (resident_ != nullptr && layer_ >= 0) {
                const auto _tl = std::chrono::steady_clock::now();

                wp = resident_->ensure_resident(layer_, eid, 0, src,
                                               static_cast<int64_t>(gb), nullptr);
                if (kEsProf) {
                    prof_lookup_ms +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _tl)
                            .count();
                }
            }
            if (wp == nullptr) {
                if (!kNoH2D) {
                    const auto _t = std::chrono::steady_clock::now();
                    const cudaError_t _e = cudaMemcpyAsync(d_w_, src,
                        static_cast<size_t>(gb), cudaMemcpyHostToDevice, st);
                    prof_h2d_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _t).count();
                    if (_e != cudaSuccess) { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #32\n"); ++cf; } return false; }
                }
                wp = d_w_;
            }
            if (!es_gemv_dispatch(gate.type_id, wp,
                                  static_cast<const float*>(d_x_), dg,
                                  rpe_g, n_in_g, st)) {
        if (error && error->empty()) *error = "fb_tag_1103";
                { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #35\n"); ++cf; } return false; }
            }
        }
        // up
        {
            const uint8_t* src =
                up.data + static_cast<int64_t>(eid) * rpe_u * rb_u;
            const void* wp = nullptr;
            if (resident_ != nullptr && layer_ >= 0) {
                const auto _tl = std::chrono::steady_clock::now();

                wp = resident_->ensure_resident(layer_, eid, 1, src,
                                               static_cast<int64_t>(ub), nullptr);
                if (kEsProf) {
                    prof_lookup_ms +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _tl)
                            .count();
                }
            }
            if (wp == nullptr) {
                if (!kNoH2D) {
                    const auto _t = std::chrono::steady_clock::now();
                    const cudaError_t _e = cudaMemcpyAsync(d_w_, src,
                        static_cast<size_t>(ub), cudaMemcpyHostToDevice, st);
                    prof_h2d_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _t).count();
                    if (_e != cudaSuccess) { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #36\n"); ++cf; } return false; }
                }
                wp = d_w_;
            }
            if (!es_gemv_dispatch(up.type_id, wp,
                                  static_cast<const float*>(d_x_), dy,
                                  rpe_u, n_in_u, st)) {
        if (error && error->empty()) *error = "fb_tag_1148";
                { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #39\n"); ++cf; } return false; }
            }
        }
        // swiglu（GPU）
        if (cuda::swiglu_f32(dg, dy, act, inter, limit, st) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_1153";
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #40\n"); ++cf; } return false; }
        }
        // down
        {
            const uint8_t* src =
                down.data + static_cast<int64_t>(eid) * rpe_d * rb_d;
            const void* wp = nullptr;
            if (resident_ != nullptr && layer_ >= 0) {
                const auto _tl = std::chrono::steady_clock::now();

                wp = resident_->ensure_resident(layer_, eid, 2, src,
                                               static_cast<int64_t>(db), nullptr);
                if (kEsProf) {
                    prof_lookup_ms +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _tl)
                            .count();
                }
            }
            if (wp == nullptr) {
                if (!kNoH2D) {
                    const auto _t = std::chrono::steady_clock::now();
                    const cudaError_t _e = cudaMemcpyAsync(d_w_, src,
                        static_cast<size_t>(db), cudaMemcpyHostToDevice, st);
                    prof_h2d_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _t).count();
                    if (_e != cudaSuccess) { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #41\n"); ++cf; } return false; }
                }
                wp = d_w_;
            }
            if (!es_gemv_dispatch(down.type_id, wp, act, dout, rpe_d,
                                  n_in_d, st)) {
        if (error && error->empty()) *error = "fb_tag_1196";
                { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #44\n"); ++cf; } return false; }
            }
        }
        // 加权累加（GPU）
        if (cuda::axpy_acc_f32(acc, dout, ww, dim, st) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_1201";
            { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #45\n"); ++cf; } return false; }
        }
        stats_.bytes_moved += gb + ub + db;
    }

    // 唯一一次同步 + 唯一一次 D2H
    const auto _ts0 = std::chrono::steady_clock::now();
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        if (error) *error = "forward_batch: 同步失败";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #46\n"); ++cf; } return false; }
    }
    const double _sync_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - _ts0).count();
    if (cudaMemcpyAsync(y, acc, static_cast<size_t>(dim) * sizeof(float),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        if (error && error->empty()) *error = "fb_tag_1216";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #47\n"); ++cf; } return false; }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        if (error) *error = "forward_batch: D2H 同步失败";
        { static int cf = 0; if (cf < 8) { std::fprintf(stderr,
        "[FBCK] hit #48\n"); ++cf; } return false; }
    }

    if (kEsProf) {
        prof_experts += n;
        prof_launch_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - _tk0).count();
        if (++prof_layers >= 40) {
            std::fprintf(stderr,
                "[ES2] 40 层: 专家 %d  整函数 %.1f ms  "
                "ensure_resident %.1f ms  H2D入队 %.1f ms  "
                "首次sync %.1f ms\n",
                prof_experts, prof_launch_ms, prof_lookup_ms, prof_h2d_ms,
                _sync_ms);
            prof_experts = 0; prof_layers = 0;
            prof_lookup_ms = prof_h2d_ms = prof_launch_ms = 0.0;
        }
    }
    return true;
}

bool ExpertStream::forward(const QuantWeight& gate, const QuantWeight& up,
                           const QuantWeight& down, int32_t expert,
                           const float* x, float* out, int32_t dim,
                           int32_t inter, float limit, int32_t n_experts,
                           std::string* error, int32_t to_unit) {
    if (!x || !out || n_experts <= 0) {
        if (error) *error = "参数无效";
        return false;
    }
    ++stats_.serial;

    int32_t dev = device_;
    if (to_unit >= 0 &&
        to_unit < static_cast<int32_t>(unit_devices_.size())) {
        dev = unit_devices_[static_cast<size_t>(to_unit)];
    }
    if (to_unit >= 0) {
        if (to_unit >= static_cast<int32_t>(stats_.per_unit.size())) {
            stats_.per_unit.resize(static_cast<size_t>(to_unit) + 1, 0);
        }
        ++stats_.per_unit[static_cast<size_t>(to_unit)];
    }
    if (dev >= 0 && dev != device_) {
        // 换设备要重建 mover（每块卡的显存是独立的）
        if (mover_) {
            mover_->shutdown();
            delete mover_;
            mover_ = nullptr;
        }
        // 池化缓冲也属于旧设备，必须释放，否则 cudaFree 会作用在错误上下文
        if (d_x_) { cudaFree(d_x_); d_x_ = nullptr; }
        if (d_y_) { cudaFree(d_y_); d_y_ = nullptr; }
        if (d_out_) { cudaFree(d_out_); d_out_ = nullptr; }
        if (d_w_) { cudaFree(d_w_); d_w_ = nullptr; }
        cap_io_ = 0;
        cap_w_ = 0;

        std::string ierr;
        auto* m = new cuda::ExpertMover();
        if (!m->init(slot_bytes_ * 2, dev, &ierr)) {
            delete m;
            if (error) *error = "切换设备失败: " + ierr;
            return false;
        }
        mover_ = m;
        device_ = dev;

        // 在新设备上重建流水线（若启用）
    }

    {
        static int dbg = 0;
        if (dbg < 3) {
            std::fprintf(stderr,
                         "[ES] ready=%d gate=%d up=%d down=%d ok=%d\n",
                         (int)ready(), gate.type_id, up.type_id, down.type_id,
                         (int)(ready() && type_ok(gate.type_id) &&
                               type_ok(up.type_id) && type_ok(down.type_id)));
            ++dbg;
        }
    }
    if (ready() && type_ok(gate.type_id) && type_ok(up.type_id) &&
        type_ok(down.type_id)) {
        const double t0 = now_ms();
        std::string gerr;
        if (forward_gpu(gate, up, down, expert, x, out, dim, inter, limit,
                        n_experts, &gerr)) {
            stats_.gpu_ms += now_ms() - t0;
            ++stats_.gpu_experts;
            return true;
        }
        // GPU 失败：记录原因并回退
        {
            static int dbg = 0;
            if (dbg < 5) {
                std::fprintf(stderr, "[ES-GPUFAIL] %s\n", gerr.c_str());
                ++dbg;
            }
        }
    }

    const double t0 = now_ms();
    const bool ok = forward_cpu(gate, up, down, expert, x, out, dim, inter,
                                limit, n_experts, error);
    stats_.cpu_ms += now_ms() - t0;
    ++stats_.cpu_experts;
    return ok;
}

std::string ExpertStream::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    if (!ready()) {
        os << "ExpertStream: 未启用（走 CPU）\n";
        return os.str();
    }
    os << "ExpertStream: 卡 " << device_ << ", 块 " 
       << static_cast<double>(slot_bytes_) / (1024.0 * 1024.0) << " MiB\n";
    os << "  GPU 专家 " << stats_.gpu_experts << " 次, "
       << stats_.gpu_ms << " ms\n";
    os << "  CPU 专家 " << stats_.cpu_experts << " 次, "
       << stats_.cpu_ms << " ms\n";
    if (stats_.resident_lookups > 0) {
        os << "  常驻池命中 " << stats_.resident_hits << " / "
           << stats_.resident_lookups << " ("
           << (100.0 * static_cast<double>(stats_.resident_hits) /
               static_cast<double>(stats_.resident_lookups))
           << "%)\n";
    }
    os << "  搬运 " << static_cast<double>(stats_.bytes_moved) /
                            (1024.0 * 1024.0) << " MiB\n";
    return os.str();
}
// ---------------------------------------------------------------------------
// 投机预取
//
// 只负责「把权重提前搬进池」，不参与计算、不等结果、不占用关键路径的流。
// 预测命中率实测 ~65%，35% 白搬 —— 白搬只用空闲带宽；风险是占槽，
// 但紧接着真实路由就会覆盖，被挤掉的会立刻换回。
// ---------------------------------------------------------------------------
void ExpertStream::prefetch_experts(const QuantWeight& gate_exps,
                                    const QuantWeight& up_exps,
                                    const QuantWeight& down_exps,
                                    int32_t n_exp, const int32_t* ids,
                                    int32_t n) {
    {
        static int dbg0 = 0;
        if (dbg0 < 3) {
            std::fprintf(stderr,
                         "[PREFETCH] 进入 layer_=%d resident=%d n=%d n_exp=%d "
                         "slot_bytes_=%lld\n",
                         layer_, (int)(resident_ != nullptr), n, n_exp,
                         static_cast<long long>(slot_bytes_));
            ++dbg0;
        }
    }
    if (resident_ == nullptr || ids == nullptr || n <= 0 || n_exp <= 0) {
        return;
    }
#ifdef DSV41_WITH_CUDA
    if (prefetch_stream_ == nullptr) {
        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) !=
            cudaSuccess) {
            return;
        }
        prefetch_stream_ = static_cast<void*>(st);
    }
    if (exps_n_exp_ != n_exp) {
        // 每专家字节数只算一次
        exps_n_exp_ = n_exp;
        const int64_t rpe[3] = {gate_exps.n_out / n_exp, up_exps.n_out / n_exp,
                                down_exps.n_out / n_exp};
        const int64_t rb[3] = {gate_exps.row_bytes(), up_exps.row_bytes(),
                               down_exps.row_bytes()};
        if (rpe[0] <= 0 || rpe[1] <= 0 || rpe[2] <= 0 || rb[0] <= 0 ||
            rb[1] <= 0 || rb[2] <= 0) {
            exps_n_exp_ = -1;
            return;
        }
        for (int32_t t2 = 0; t2 < 3; ++t2) {
            exps_bytes_[t2] = rpe[t2] * rb[t2];
        }
    }
    if (exps_n_exp_ < 0) {
        return;
    }
    const QuantWeight* W[3] = {&gate_exps, &up_exps, &down_exps};
    void* st = prefetch_stream_;
    int64_t ok = 0;
    int64_t skipped = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t eid = ids[i];
        if (eid < 0 || eid >= n_exp) {
            continue;
        }
        for (int32_t t2 = 0; t2 < 3; ++t2) {
            // 槽装不下的张量直接跳过：ensure_resident 开头就有
            //   if (bytes > cfg_.slot_bytes) return nullptr
            // 而 IQ2_XS 的 gate/up 是 3.25 MiB > 3 MiB 槽 -> 永远失败。
            if (exps_bytes_[t2] > slot_bytes_) {
                ++skipped;
                continue;
            }
            const uint8_t* src =
                W[t2]->data + static_cast<int64_t>(eid) * exps_bytes_[t2];
            // ★ 键必须是下一层（layer_+1）：这些专家是给 L+1 用的。
            //   用 layer_ 会存成 (L, eid, tag)，下一层查 (L+1, ...) 全 miss，
            //   720 条僵尸条目占满槽 -> 驱逐还在飞的拷贝 -> 崩。
            const void* got = resident_->ensure_resident(
                layer_ + 1, eid, t2, src, exps_bytes_[t2], nullptr, st);
            if (got != nullptr) {
                ++ok;
            } else {
                ++skipped;
            }
        }
    }
    // 实验：同步预取流，排除「拷贝还在飞就被驱逐」这类竞争。
    // 如果同步后不崩，说明崩溃来自 in-flight 竞争；
    // 如果仍崩，说明问题在 ensure_resident 本身。
    {
        static const bool kSync = [] {
            return std::getenv("DSV41_PREFETCH_SYNC") != nullptr;
        }();
        if (kSync) {
            cudaStreamSynchronize(static_cast<cudaStream_t>(prefetch_stream_));
        }
    }
    {
        static int dbg = 0;
        if (dbg < 6) {
            std::fprintf(stderr,
                         "[PREFETCH] layer=%d 预测 %d 个专家 -> 装进 %lld 块，跳过 %lld 块"
                         "（槽 %lld B，gate/up %lld B，down %lld B）\n",
                         layer_, n, static_cast<long long>(ok),
                         static_cast<long long>(skipped),
                         static_cast<long long>(slot_bytes_),
                         static_cast<long long>(exps_bytes_[0]),
                         static_cast<long long>(exps_bytes_[2]));
            ++dbg;
        }
    }
#else
    (void)gate_exps; (void)up_exps; (void)down_exps; (void)n_exp;
#endif
}


}  // namespace dsv41
