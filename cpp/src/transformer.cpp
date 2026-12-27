// ============================================================================
// transformer.cpp
// ============================================================================
#include "transformer.hpp"

#include "block_forward.hpp"
#include "cuda/gemv_q8.cuh"
#include "cuda/gemv_qk.cuh"

#include <chrono>
#include <climits>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace dsv41 {

namespace {

bool load_f32_vec(const GgufLoader& loader, const std::string& name,
                  std::vector<float>* dst) {
    QuantWeight t;
    if (!weight_by_name(loader, name, &t)) return false;
    const int64_t n = t.n_in * t.n_out;
    if (n <= 0) return false;
    dst->assign(static_cast<size_t>(n), 0.0f);
    return dequant_row(t, 0, dst->data());
}

// V4.1 的真实 config 值（inference/config.json + GGUF 元数据）
constexpr int32_t kRatios[43] = {
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0
};
constexpr int32_t kKvSrc[4] = {2, 8, 14, 20};
constexpr int32_t kIdxSrc[8] = {2, 8, 14, 20, 24, 28, 32, 36};
constexpr int32_t kEngram[2] = {1, 14};
constexpr int32_t kMtpTgt[3] = {37, 38, 39};
constexpr int32_t kCandSrc = 20;

}  // namespace

bool Transformer::load(const GgufLoader& loader, const ModelParams& p,
                       std::string* error) {
    p_ = p;

    // ---- 顶层权重 ----
    if (!weight_by_name(loader, "token_embd.weight", &embed_)) {
        if (error) *error = "缺少 token_embd.weight";
        return false;
    }
    if (!weight_by_name(loader, "output.weight", &head_)) {
        if (error) *error = "缺少 output.weight";
        return false;
    }
    if (!load_f32_vec(loader, "output_norm.weight", &output_norm_)) {
        if (error) *error = "缺少 output_norm.weight";
        return false;
    }
    if (embed_.n_in != p.dim || embed_.n_out != p.vocab_size) {
        if (error) *error = "token_embd 形状不符";
        return false;
    }

    // ---- 层角色 ----
    roles_ = build_layer_roles(p.n_layers, kRatios, 43, kKvSrc, 4, kIdxSrc, 8,
                               kCandSrc, kEngram, 2, kMtpTgt, 3);

    // ---- GPU 权重常驻 ----
    //
    // 只有显式给了 gpu_devices 才启用。未启用时 gpu_store_ 是空壳，
    // 所有权重走 CPU，测试结果可复现。
    if (!p.gpu_devices.empty()) {
        std::string gerr;
        if (!gpu_store_.init(p.gpu_devices, p.gpu_reserved_bytes, &gerr)) {
            // 初始化失败不阻断推理，退回 CPU（不覆盖 *error，避免误判为致命错误）
            gpu_init_warning_ = gerr;
        }
    }

    // ---- LM head 与 embedding 常驻显存 ----
    //
    // 实测 LM head 走 CPU 要 1927 ms/token（占总量 35%），
    // 而同一个张量在 GPU 上做 GEMV 只要 37.6 ms（14.4 GB/s）。
    // 差 51 倍，纯粹是因为之前没挂。
    //
    // 两个都是 (5120, 129280) Q6_K，各 543 MB。当前显存够（用 4.5/7.9 GiB）。
    //
    // 失败不阻断：挂不上就退回 CPU，只是慢。
    if (gpu_store_.ready()) {
        if (const GpuTensor* g = gpu_store_.ensure(loader, "output.weight",
                                                   nullptr)) {
            head_.gpu = g;
        }
        if (const GpuTensor* g = gpu_store_.ensure(loader, "token_embd.weight",
                                                   nullptr)) {
            embed_.gpu = g;
        }
    }

    // ---- 按实测带宽给每张卡定角色 ----
    //
    // 用户要求：MOE 路由层、共享专家、热专家放低带宽卡；
    //          需要流式搬运的路由专家放高带宽卡。
    //
    // 因为前者常驻不搬（不吃带宽），后者每 token 都要 H2D（吃带宽）。
    if (!p.gpu_devices.empty()) {
        device_bandwidth_.assign(p.gpu_devices.size(), 0);
        if (p.probe_device_bandwidth) {
            for (size_t i = 0; i < p.gpu_devices.size(); ++i) {
                device_bandwidth_[i] = probe_h2d_bandwidth(p.gpu_devices[i]);
            }
        }
        // 按带宽找最低/最高的设备号
        int32_t lo_dev = p.gpu_devices[0];
        int32_t hi_dev = p.gpu_devices[0];
        int64_t lo_bw = INT64_MAX, hi_bw = -1;
        for (size_t i = 0; i < p.gpu_devices.size(); ++i) {
            const int64_t bw = device_bandwidth_[i];
            const int32_t dev = p.gpu_devices[i];
            if (bw <= 0) continue;
            if (bw < lo_bw) { lo_bw = bw; lo_dev = dev; }
            if (bw > hi_bw) { hi_bw = bw; hi_dev = dev; }
        }
        // 稳定化：两卡带宽差异不足 15% 时视为相同，
        // 用设备号小的当 resident，避免噪声导致角色翻转。
        //
        // 实测同一对卡三次探测：2.24 vs 2.39 / 4.28 vs 2.52 / 2.92 vs 2.01，
        // 第一次两卡几乎相同，角色完全由噪声决定。
        // 单卡：两个角色都是同一张卡，**必须在这里早退**。
        //
        // 否则下面 `ratio < 1.15` 必然成立（lo_bw == hi_bw，ratio == 1.0），
        // 然后去读 gpu_devices[1] —— size()==1 时是越界 UB。
        // 实测越界读到 615 / 543 这类垃圾设备号，传进 gpu_store_ 后
        // 「按角色分卡」完全失效（prefer_device 匹配不上任何槽）。
        if (p.gpu_devices.size() <= 1) {
            resident_device_ = p.gpu_devices.empty() ? -1 : p.gpu_devices[0];
            stream_device_ = resident_device_;
        } else if (hi_bw > 0 && lo_bw > 0 && lo_bw != INT64_MAX) {
            const double ratio = static_cast<double>(hi_bw) /
                                 static_cast<double>(lo_bw);
            if (ratio < 1.15) {
                lo_dev = (p.gpu_devices[0] < p.gpu_devices[1])
                             ? p.gpu_devices[0]
                             : p.gpu_devices[1];
                hi_dev = (p.gpu_devices[0] < p.gpu_devices[1])
                             ? p.gpu_devices[1]
                             : p.gpu_devices[0];
            }
        }

        // 单卡已在上面早退设好；多卡才按带宽角色赋值。
        if (p.gpu_devices.size() > 1) {
            resident_device_ = p.resident_on_high_bw ? hi_dev : lo_dev;
            stream_device_ = hi_dev;
        }

        // 显式覆盖：环境变量优先于自动探测。
        //
        // 为什么需要：自动探测的带宽本身不稳定（实测同一对卡
        // 三次得到卡0 2.24 / 4.28 / 2.92 GB/s），角色每次都可能翻转，
        // 显存分布跟着变，双卡性能在 1605~2276 ms 之间乱跳。
        // 硬件事实（卡0 x16、卡1 x8）比实时探测可靠得多。
        if (const char* rg = std::getenv("DSV41_RESIDENT_GPU")) {
            const int32_t d = std::atoi(rg);
            bool ok_dev = false;
            for (int32_t dd : p.gpu_devices) {
                if (dd == d) ok_dev = true;
            }
            if (ok_dev) resident_device_ = d;
        }
        if (const char* sg = std::getenv("DSV41_STREAM_GPU")) {
            const int32_t d = std::atoi(sg);
            bool ok_dev = false;
            for (int32_t dd : p.gpu_devices) {
                if (dd == d) ok_dev = true;
            }
            if (ok_dev) stream_device_ = d;
        }

        std::fprintf(stderr,
                     "[ROLE] lo=%d(%.2fGB/s) hi=%d(%.2fGB/s) -> resident=%d stream=%d\n",
                     lo_dev, lo_bw / 1e9, hi_dev, hi_bw / 1e9,
                     resident_device_, stream_device_);
        for (size_t bi = 0; bi < device_bandwidth_.size(); ++bi) {
            std::fprintf(stderr, "[BW] dev=%d %.3f GB/s\n",
                         p.gpu_devices[bi], device_bandwidth_[bi] / 1e9);
        }

        // 告诉 store 按角色选卡：常驻 -> 低带宽，流式专家 -> 高带宽
        gpu_store_.set_role_devices(resident_device_, stream_device_);

        // 注意力专用卡。
        //
        // 用户要求：注意力（每层 60 MiB x 40 层 = 2.4 GiB）单独跑一张卡，
        // 不跟专家流式抢显存和带宽，也不占用做视频输出/游戏的那张。
        //
        // 用环境变量显式指定，因为设备枚举顺序取决于驱动/插槽，
        // 不能假设 0=输出、1=游戏、2=注意力。
        //   DSV41_ATTN_GPU=<设备号>
        // 不设或 -1 时行为与之前完全一致。
        if (const char* ag = std::getenv("DSV41_ATTN_GPU")) {
            const int32_t dev = std::atoi(ag);
            bool in_list = false;
            for (int32_t d : p.gpu_devices) {
                if (d == dev) in_list = true;
            }
            if (dev >= 0 && in_list) {
                gpu_store_.set_attention_device(dev);
            } else if (dev >= 0) {
                gpu_init_warning_ += " [attn_gpu: 设备 " + std::to_string(dev) +
                                     " 不在 gpu_devices 里]";
            }
        }

        // 单卡修正已提前到带宽比较之前（见上方早退），这里不需要了。
    }

    // ---- 专家常驻池 ----
    //
    // 必须在 GpuWeightStore 之后创建（用剩余显存）。
    // 单槽按「单专家最大张量字节」给，V4.1 IQ1_S 是 2.4 MB，
    // IQ2_XXS 的 down 更大（3.2 MB），统一按 4 MB 留余量。
    //
    // 命中时 run_gemv 直接用池里的指针，跳过 cudaMemcpy。
    if (!p.gpu_devices.empty()) {
        // ---- 先挑「专家该放哪张卡」----
        //
        // 关键约束：这两张卡之间没有 P2P，常驻池里的显存指针只能在
        // 同一张卡上的 kernel 里用。所以池必须和 ExpertStream 同卡。
        //
        // 卡0 的显存已经被 GpuWeightStore（注意力 + 共享专家）占到 6.8 GiB，
        // 只剩 1 GiB 出头，装不下几个专家；卡1 基本全空。
        // 所以默认挑**显存最空闲**的那张卡跑专家。
        //
        // DSV41_EXPERT_GPU=<设备号> 可显式指定。
        int32_t expert_dev = p.gpu_devices[0];
        bool forced = false;
        if (const char* eg = std::getenv("DSV41_EXPERT_GPU")) {
            const int32_t d = std::atoi(eg);
            for (int32_t dd : p.gpu_devices) {
                if (dd == d) { expert_dev = d; forced = true; }
            }
        }
        if (!forced) {
            size_t best = 0;
            for (int32_t d : p.gpu_devices) {
                if (cudaSetDevice(d) != cudaSuccess) continue;
                size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
                if (fr > best) { best = fr; expert_dev = d; }
            }
        }

        // ---- 按实际模型算出「一个专家张量最大占多少字节」----
        //
        // 用户方案：加载阶段就把当前模型的**最大**专家找出来，留一个这么大的
        // 槽就够了，其余显存按这个尺寸尽量多装专家。
        // 因为 V4.1 Flash 做了专家均衡，找不找出热点专家都无所谓。
        //
        // 为什么必须这么算（原来的坑）：槽大小是写死的常量
        //   decode 路径 4 MiB / 批量路径 3 MiB
        // 而实际张量是 2.90~3.04 MiB（IQ2_XS，2304 行 x 5120 宽）。
        // 3.04 > 3，于是批量路径建的池**永远**报
        //   "ResidentPool: 专家字节超槽容量"
        // 与卡上还剩多少显存完全无关 —— 槽大小是先切好的，装不下就是装不下。
        auto calc_max_expert_bytes = [&]() -> int64_t {
            int64_t mx = 0;
            for (size_t li = 0; li < layers_.size(); ++li) {
                int32_t ne = 384;
                if (li < block_params_.size() &&
                    block_params_[li].ffn.n_experts > 0) {
                    ne = block_params_[li].ffn.n_experts;
                }
                const QuantWeight* W[3] = {&layers_[li].ffn.gate_exps,
                                           &layers_[li].ffn.up_exps,
                                           &layers_[li].ffn.down_exps};
                for (int32_t t2 = 0; t2 < 3; ++t2) {
                    const QuantWeight& q = *W[t2];
                    const int64_t rb = q.row_bytes();
                    if (rb <= 0 || q.n_out <= 0 || ne <= 0) continue;
                    const int64_t rpe = q.n_out / ne;
                    const int64_t b = rpe * rb;
                    if (b > mx) mx = b;
                }
            }
            // 兜底：权重还没载入时给 4 MiB（decode 路径一直用的值，够 IQ2_XS）
            if (mx <= 0) mx = 4LL << 20;
            // 向上对齐到 64 KiB，给对齐/填充留余量
            return ((mx + (64 << 10) - 1) / (64 << 10)) * (64 << 10);
        };

        {
            const int64_t mb = calc_max_expert_bytes();
            std::fprintf(stderr,
                         "[POOL] 模型最大专家张量 -> 槽 %.2f MiB（按实际模型算，"
                         "不是写死常量）\n",
                         static_cast<double>(mb) / (1024.0 * 1024.0));
        }

        ResidentConfig rc;
        rc.device = expert_dev;
        rc.slot_bytes = calc_max_expert_bytes();
        // 常驻池不能把显存吃光：ExpertStream 还要在每张卡上
        // 分配 d_w_（slot_bytes * 2 = 32 MiB）和几块输入输出缓冲。
        //
        // 实测后果（单卡 2 GiB 池）：cudaMalloc(d_w_, 16 MiB) 失败，
        // forward_gpu 返回 false，所有专家静默回退 CPU，
        // 耗时从 1.6 秒涨到 43 秒。因为这个函数不报错，
        // 只表现为「GPU 专家 0 次」，极难发现。
        //
        // 每张卡预留 64 MiB，从池容量里扣。
        constexpr int64_t kStreamReservePerCard = 128LL << 20;
        int64_t pool_budget = p.expert_resident_bytes;
        {
            // 没给上限（或给了很大）时，按该卡**实际剩余显存**算，
            // 而不是写死 6 GiB —— 原来那个 6 GiB 门槛在 8 GiB 卡上
            // 永远达不到，导致常驻池从来没启用过。
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(expert_dev) == cudaSuccess &&
                cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                const int64_t avail =
                    static_cast<int64_t>(fr) - kStreamReservePerCard;
                if (pool_budget <= 0 || pool_budget > avail) {
                    pool_budget = avail > 0 ? avail : 0;
                }
            } else if (pool_budget > 0) {
                pool_budget -= kStreamReservePerCard;
            }
            if (pool_budget < 0) pool_budget = 0;
        }
        rc.n_slots = static_cast<int32_t>(pool_budget / rc.slot_bytes);
        rc.enable_prefetch = false;  // 预取暂不启用（需要路由信息）

        // 三区划分：m 个专家 x 3 张量 = 3m 槽
        // 投机预取的专用槽区：默认 18 = 一层 6 个路由专家 x 3 块
        // （gate/up/down 各 2.90~3.04 MiB，一块一槽）。只占 54 MiB 显存。
        // 实测投机预取不成立（预取开销 > 省下的），默认 0 = 关掉专用区。
        // DSV41_PREFETCH_SLOTS=18 可打开实验。
        {
            int32_t pf = 0;   // 默认 0：投机预取实测不成立（见 commit）
            if (const char* v = std::getenv("DSV41_PREFETCH_SLOTS")) {
                pf = std::atoi(v);
            }
            rc.prefetch_slots = pf > 0 ? pf : 0;
        }
        if (p.resident_zone_m > 0) {
            const int32_t m_slots = p.resident_zone_m * 3;
            rc.compute_slots = m_slots;
            rc.prefetch_slots = m_slots;
            if (rc.hot_slots() <= 0) {
                gpu_init_warning_ += " [三区: m 过大，热区为空]";
            }
        }
        expert_device_ = expert_dev;
        {
            static int dbg = 0;
            if (dbg < 2) {
                std::fprintf(stderr,
                             "[POOL] expert_dev=%d slots=%d (%.2f GiB) budget=%lld MiB\n",
                             expert_dev, rc.n_slots,
                             rc.n_slots * 4.0 / 1024.0,
                             (long long)(pool_budget >> 20));
                ++dbg;
            }
        }
        // 暂不建池 —— 等 ExpertStream 在 expert_dev 上分配完自己的
        // 缓冲之后再用真正剩余的显存建（见后面的「专家流绑卡」段）。
        // 默认**启用**（池的 H2D 已改成异步后实测确实更快）。
        //
        // 改成默认关的原因：干净 A/B 实测（双卡、页热、16 token、同一构建）
        //   池关闭: moe_experts 983.1 ms, 总计 1397.1 ms, 0.603 tok/s
        //   池开启: moe_experts 1088.8 ms, 总计 1519.3 ms, 0.568 tok/s
        // 池命中率确实有 73.8%（2658/3600），但整体**反而慢 106 ms**。
        //
        // 最可能的原因：池 miss 时走的是阻塞式 cudaMemcpy，而池关闭时走的是
        // 流上的 cudaMemcpyAsync（可重叠）。26% 的 miss x 240 = 63 次阻塞拷贝/token，
        // 把 GPU 流水线全堵死了。
        //
        // 修法：把池 miss 时的阻塞 cudaMemcpy 改成**调用方同流的 cudaMemcpyAsync**
        // （expert_resident.cpp 两处，用 matvec_stream()）。修完再测：
        //   池关闭: moe_experts 825.5 ms, 总计 1237.4 ms, 0.751 tok/s
        //   池开启: moe_experts 669.9 ms, 总计  970.8 ms, 0.893 tok/s   <- 快 266 ms
        // token 序列两者完全一致。
        pending_pool_rc_ = rc;
        pending_pool_ =
            (rc.n_slots > 0) &&
            (std::getenv("DSV41_NO_RESIDENT_POOL") == nullptr);
        // 实测：1600 MB = 400 槽 = 133 个专家，而每 token 要 240 个不同专家，
        // 命中率 0%，还多了 LRU 开销（5.6 -> 8.7 秒）。
        // 只有在显存足够装下大部分专家时才有意义。
        //
        // 当前 GpuWeightStore 已占 6.2 GiB，剩 1.7 GiB 远不够。
        // 所以默认不接：让它保持 ready 但不用，将来显存宽裕时再开。
        // 池 ready 就挂。原来的门槛是 expert_resident_bytes >= 6 GiB，
        // 在 8 GiB 卡上永远不成立 —— 常驻池从来没启用过。
        // 真正要保证的是「池和 ExpertStream 同卡」，下面统一处理。
    }
    // ---- 六层调度 ----
    //
    // 只建放置方案，不改动实际搬运路径。
    // 目的是让上层能查询「这个专家现在在哪层/该去哪张卡」，
    // 为后续真正按计划搬运做准备。
    // 失败不阻断推理：退化为「全部从 L5 读」。
    if (p.enable_tiering) {
        ModelConfig cfg;
        cfg.num_hidden_layers = p.n_layers;
        cfg.n_routed_experts = p.block.ffn.n_experts;
        std::string terr;
        if (!sharded_.init(cfg, p.storage, kUDIQ1S, cfg.n_routed_experts,
                           &terr)) {
            gpu_init_warning_ += " [tiering: " + terr + "]";
        }
    }

    // ---- 专家热缓存 + 投机预取 ----
    //
    // 容量按「每卡 expert_cache_bytes_per_unit」给，卡数与 gpu_devices 一致。
    // 全部失败都不阻断推理：没有缓存就退回「每次搬」，只是慢。
    if (p.enable_expert_cache && !p.gpu_devices.empty()) {
        ExpertCacheConfig cc;
        cc.unit_capacity.assign(p.gpu_devices.size(),
                                p.expert_cache_bytes_per_unit);
        cc.enable_prefetch = true;
        cc.enable_eviction = true;
        // 单专家字节：层 0-19 全 IQ1_S，用实测值 6,912,000
        cc.expert_bytes = 6912000;
        std::string cerr;
        if (!expert_cache_.init(cc, &cerr)) {
            gpu_init_warning_ += " [cache: " + cerr + "]";
        }
    }

    // ---- 专家 GPU 流式 ----
    //
    // 路由专家装不进显存（384 x 40 层 = 107 GiB），只能按 token 流式。
    // 实测单专家 IQ1_S 在 CPU 要 82.3 ms，GPU 只要 0.588 ms。
    // 槽位 4 MiB：单专家 gate/up（5120x2304）各 2.3 MB，down 同量级，够用。
    if (!p.gpu_devices.empty()) {
        std::string serr;
        // 多卡：每张卡一个独立的 ExpertStream。
        //
        // 为什么（B 方案）：
        //   单个 ExpertStream 只持有一个 device_ 和一套显存缓冲，
        //   所有流式专家都挤在同一张卡。
        //   实测后果是另一张卡在加载阶段装完自己的份额后完全闲置
        //   （卡0 显存停在 909 MiB 不动），空闲 5 秒被驱动按 idle
        //   降到 300 MHz（clocks_throttle_reasons = 0x1 GpuIdle），
        //   之后整个推理跑在 300 MHz 上。
        //
        //   每卡一个实例后，两张卡都要上传并处理自己的专家，
        //   全程有负载；推理时两个专家并行，吞吐也翻倍。
        //
        // 历史教训（2026-10-31）：当时把流式专家分到两卡后慢了 47 倍，
        // 原因是每个专家都 cudaSetDevice 切上下文。
        // 现在 gpu_weights 里有 set_device_cached，同一卡连续调用不切换，
        // 可以重试。
        if (p.expert_split_across_gpus && p.gpu_devices.size() > 1) {
            multi_streams_.clear();
            multi_streams_.resize(p.gpu_devices.size());
            bool all_ok = true;
            for (size_t i = 0; i < p.gpu_devices.size(); ++i) {
                multi_streams_[i] = std::make_unique<ExpertStream>();
                std::string es;
                // 每卡 16 MiB 缓冲（单专家 gate/up/down 各 2.4 MB）
                if (!multi_streams_[i]->init(p.gpu_devices[i], 16LL << 20,
                                             &es)) {
                    gpu_init_warning_ += " [stream" + std::to_string(i) +
                                         ": " + es + "]";
                    std::fprintf(stderr, "[INITFAIL] stream%zu dev=%d: %s\n",
                                 i, p.gpu_devices[i], es.c_str());
                    all_ok = false;
                    break;
                }
                std::fprintf(stderr, "[INITOK] stream%zu dev=%d\n", i,
                             p.gpu_devices[i]);
            }
            // DSV41_NO_GPU_EXPERTS=1 强制专家走 CPU 路径，
            // 用于 CPU vs GPU 的数值一致性比对。
            if (all_ok && std::getenv("DSV41_NO_GPU_EXPERTS") == nullptr) {
                use_expert_stream_ = true;
            } else {
                multi_streams_.clear();
            }
        }
        if (!use_expert_stream_ &&
            std::getenv("DSV41_NO_GPU_EXPERTS") == nullptr &&
            expert_stream_.init(p.gpu_devices[0], 16LL << 20, &serr)) {
            // ---- 多卡：把 unit -> device 映射接上 ----
            //
            // 用户的核心要求：专家拆到不同卡（并联），不是层拆到不同卡（串联）。
            // ShardedMoE 已经算好每个专家该去哪个 unit，
            // 这里把 unit 编号映射到真实的 CUDA 设备号。
            //
            // 单卡时映射是恒等的（unit 0 -> device），多卡时按顺序分配。
            if (p.gpu_devices.size() > 1 && !p.expert_split_across_gpus) {
                // 默认不把**流式专家**分到多卡。
                //
                // 实测（2026-10-31，卡0 5.43 GB/s + 卡1 1.53 GB/s）：
                //   单卡0: 1.95 s/token   专家 1087 ms
                //   双卡 : 70.0 s/token   专家 51607 ms   <- 慢 47 倍
                //
                // 原因是流式专家分到两张卡后，每个专家都要
                // cudaSetDevice 切换上下文 + 各自一次 H2D/D2H，
                // 而 ExpertStream 只有一个显存缓冲，无法跨卡并行。
                //
                // 用户要的「专家拆到不同卡」针对的是**常驻**部分
                // （由 GpuWeightStore 的角色分卡实现），
                // 不是让流式路径反复切卡。
                std::vector<int32_t> unit_dev;
                unit_dev.reserve(p.gpu_devices.size());
                for (int32_t d : p.gpu_devices) unit_dev.push_back(d);
                expert_stream_.set_unit_devices(unit_dev);
            }
            use_expert_stream_ = true;
        } else {
        }
        // 失败不阻断：路由专家退回 CPU
    }

    // ---- 专家流绑到 expert_device_，并挂上常驻池 ----
    //
    // 顺序很重要：ExpertStream::init 会 shutdown 重建，所以必须
    // 在它之后挂池；而且池和流必须同卡（这两张卡没有 P2P，
    // 池里的显存指针只能在同卡 kernel 里用）。
    if (expert_device_ >= 0 && expert_stream_.ready() &&
        expert_stream_.device() != expert_device_) {
        std::string serr2;
        if (expert_stream_.init(expert_device_, 16LL << 20, &serr2)) {
            std::fprintf(stderr, "[POOL] 专家流重绑到卡 %d\n", expert_device_);
        } else {
            gpu_init_warning_ += " [restream: " + serr2 + "]";
        }
    }
    // ---- 现在才建常驻池（ExpertStream 的缓冲已经先占好了）----
    //
    // ★★ 2026-11-22：必须要求 expert_stream_ 真的 ready ★★
    //
    // 这个 resident_ 池**只被 expert_stream_ 使用**。双卡时实际走的是
    // multi_streams_（[MOE] n_streams=2 use_stream=1 es=... ready=0），
    // expert_stream_ 根本没用上 —— 但它照样吃了 5.45 GiB 显存，
    // 把两张卡都压到只剩 515 MiB，于是 attention 的 Q6_K GEMV 直接
    // out of memory，OOM 之后 CUDA 上下文被污染，紧接着就是
    // n illegal memory access was encountered，全部回退 CPU。
    //
    // 所以：stream 没 ready 就**一个字节都不分配**。
    if (pending_pool_ && expert_stream_.ready()) {
        // 必须**先**把 GEMV 的 scratch 占下来，否则池会把显存吃干净，
        // 第一次 attention GEMV 就 OOM 并静默回退 CPU（实测损失 ~296 ms/token）。
        //
        // 注意要**给每张卡都留**：attention / 共享专家在 GpuWeightStore 所在卡，
        // 路由专家在 expert_device_，两者通常不是同一张卡。
        // 只给专家卡预留会让共享专家那边每次 cudaMalloc 失败 —— 实测
        // moe_shared 从 53 ms 暴涨到 224 秒。
        //
        // 32768 覆盖 wq_b 的输出维（最大的一项），四块 x2 余量共 1 MB/卡。
        for (int32_t _d : p.gpu_devices) {
            gpu_scratch_reserve(_d, 32768);
        }

        ResidentConfig rc = pending_pool_rc_;
        rc.device = expert_stream_.ready() ? expert_stream_.device()
                                           : expert_device_;
        // 重新按「当前真实剩余显存」定槽数
        constexpr int64_t kReserve = 768LL << 20;
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(rc.device) == cudaSuccess &&
            cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            const int64_t avail = static_cast<int64_t>(fr) - kReserve;
            const int32_t slots =
                avail > 0 ? static_cast<int32_t>(avail / rc.slot_bytes) : 0;
            if (slots < rc.n_slots) rc.n_slots = slots;
        }
        std::string rerr;
        if (rc.n_slots > 0 && resident_.init(rc, &rerr)) {
            std::fprintf(stderr,
                         "[POOL] dev=%d slots=%d (%.2f GiB)\n", rc.device,
                         rc.n_slots, rc.n_slots * 4.0 / 1024.0);
        } else {
            gpu_init_warning_ += " [resident: " + rerr + "]";
        }
    }
    if (resident_.ready() && expert_stream_.ready() &&
        resident_.device() == expert_stream_.device()) {
        expert_stream_.set_resident_pool(&resident_);
        std::fprintf(stderr, "[POOL] 常驻池已挂到卡 %d\n",
                     expert_stream_.device());
    } else if (resident_.ready()) {
        gpu_init_warning_ += " [pool: 池与专家流不同卡，未挂]";
    }


    // ---- 逐层载入权重 ----
    layers_.resize(static_cast<size_t>(p.n_layers));
    for (int32_t l = 0; l < p.n_layers; ++l) {
        std::string sub;
        if (!load_block_weights(loader, l, &layers_[static_cast<size_t>(l)],
                                &sub, &gpu_store_)) {
            if (error) {
                *error = "layer " + std::to_string(l) + ": " + sub;
            }
            return false;
        }
    }

    // ---- 每卡一个专家常驻池（用户方案）----
    //
    // 用户原话：「常驻全放低带宽的卡，但是剩下的空间要装专家，
    //           怎么分卡装专家要按综合最优解去分」
    //
    // 做法：
    //   1. 常驻权重（注意力/共享专家/LM head）按角色分卡，
    //      已经由 GpuWeightStore 的 resident_device_ 决定，全在低带宽卡。
    //   2. 每张卡再建一个专家池，吃它剩下的显存。
    //   3. 专家按 (layer,eid) 哈希分到两卡，同一专家永远同卡，
    //      每张卡的池只管自己那张卡上的专家。
    //
    // 与单池的区别：单池只绑 gpu_devices[0]，另一张卡的剩余显存白扔。
    if (multi_streams_.size() > 1) {
        resident_pools_.clear();
        resident_pools_.resize(multi_streams_.size());

        // 池容量：按该卡当前实际剩余显存算，扣掉预留。
        //
        // 关键：先查 cudaMemGetInfo 再分配，不能按配置硬来。
        // 之前单池配 2 GiB 把卡吃满，ExpertStream 连 2 MiB 都拿不到，
        // 全部专家静默回退 CPU，耗时从 1.6 秒变 43 秒。
        // 给 kernel 临时 / 对齐 / attention 的 GEMV scratch 预留。
        //
        // 384 MiB 太小：双卡时每卡建池后只剩 513 MiB，attention 的 Q6_K GEMV
        // 直接 out of memory，OOM 后 CUDA 上下文被污染，紧接着
        // n illegal memory access was encountered，全部回退 CPU，
        // token 从 1.1 秒变成 23 秒。
        //
        // 1.5 GiB 的依据：attention 每层要做 wq_a/wq_b/wkv/wo_a(8组)/wo_b，
        // 加上 8 组独立缓冲和 float 工作区；加上常驻池是最后一块
        // （多占无益，少占致命），所以宁可留宽。
        constexpr int64_t kReserve = 768LL << 20;
        // 槽大小 = **实际模型里最大的专家张量**。
        //
        // 为什么不用写死的 3 MiB：实际张量 3.04 MiB（IQ2_XS，2304x5120），
        // 3.04 > 3 会让池永远报「专家字节超槽容量」，与剩余显存无关。
        //
        // 为什么这等价于「只留一个槽、其余按实际大小装」：
        // V4.1 每个专家张量尺寸相同，offset[i] = i * max_bytes 就是紧排，
        // 不会因为槽按最大尺寸切而浪费。
        int64_t kSlotBytes = 0;
        for (size_t li = 0; li < layers_.size(); ++li) {
            int32_t ne = 384;
            if (li < block_params_.size() &&
                block_params_[li].ffn.n_experts > 0) {
                ne = block_params_[li].ffn.n_experts;
            }
            const QuantWeight* W[3] = {&layers_[li].ffn.gate_exps,
                                       &layers_[li].ffn.up_exps,
                                       &layers_[li].ffn.down_exps};
            for (int32_t t2 = 0; t2 < 3; ++t2) {
                const QuantWeight& q = *W[t2];
                const int64_t rb = q.row_bytes();
                if (rb <= 0 || q.n_out <= 0 || ne <= 0) continue;
                const int64_t b = (q.n_out / ne) * rb;
                if (b > kSlotBytes) kSlotBytes = b;
            }
        }
        if (kSlotBytes <= 0) kSlotBytes = 4LL << 20;
        kSlotBytes = ((kSlotBytes + (64 << 10) - 1) / (64 << 10)) * (64 << 10);

        std::fprintf(stderr, "[POOL] per-card 循环: multi_streams=%zu gpu_devices=%zu\n",
                     multi_streams_.size(), p.gpu_devices.size());
        for (size_t i = 0; i < multi_streams_.size(); ++i) {
            std::fprintf(stderr,
                         "[POOL] iter i=%zu (size=%zu)\n", i,
                         multi_streams_.size());
            if (i >= p.gpu_devices.size()) {
                std::fprintf(stderr, "[POOL] i=%zu 超出 gpu_devices 范围，跳过\n", i);
                continue;
            }
            const int32_t dev = p.gpu_devices[i];
            const cudaError_t se = cudaSetDevice(dev);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "[POOL] i=%zu cudaSetDevice(%d) 失败: %s\n", i,
                             dev, cudaGetErrorString(se));
                continue;
            }

            size_t fr = 0, tot = 0;
            const cudaError_t me = cudaMemGetInfo(&fr, &tot);
            if (me != cudaSuccess) {
                std::fprintf(stderr, "[POOL] i=%zu cudaMemGetInfo 失败: %s\n", i,
                             cudaGetErrorString(me));
                continue;
            }

            const int64_t usable = static_cast<int64_t>(fr) - kReserve;
            const int64_t slots = usable > 0 ? usable / kSlotBytes : 0;
            if (slots < 16) continue;   // 太少没意义

            ResidentConfig rc;
            rc.device = dev;
            rc.slot_bytes = kSlotBytes;
            rc.n_slots = static_cast<int32_t>(slots);
            rc.enable_prefetch = false;
            {
                int32_t pf = 0;   // 默认 0：投机预取实测不成立（见 commit）
                if (const char* v = std::getenv("DSV41_PREFETCH_SLOTS")) {
                    pf = std::atoi(v);
                }
                rc.prefetch_slots = pf > 0 ? pf : 0;
            }
            if (p.resident_zone_m > 0) {
                const int32_t m_slots = p.resident_zone_m * 3;
                rc.compute_slots = m_slots;
                rc.prefetch_slots = m_slots;
                if (rc.hot_slots() <= 0) {
                    rc.compute_slots = 0;
                    rc.prefetch_slots = 0;
                }
            }

            std::fprintf(stderr,
                         "[POOL] dev=%d free=%lld MiB slots=%lld%s\n",
                         dev, (long long)(fr >> 20), (long long)slots,
                         slots < 16
                             ? "  (显存不足，跳过该卡的常驻池；本卡专家将走 L2/磁盘或 CPU)"
                             : "");
            auto pool = std::make_unique<ExpertResidentPool>();
            std::string rerr;
            if (pool->init(rc, &rerr)) {
                if (multi_streams_[i] != nullptr) {
                    multi_streams_[i]->set_resident_pool(pool.get());
                }
                resident_pools_[i] = std::move(pool);
            } else {
                gpu_init_warning_ += " [pool" + std::to_string(i) + ": " +
                                     rerr + "]";
            }
        }
    }


    // ---- KV 缓存 ----
    caches_.resize(static_cast<size_t>(p.n_layers));
    for (int32_t l = 0; l < p.n_layers; ++l) {
        const int32_t ratio = ratios_of(l);
        const int64_t max_pos = (ratio > 0) ? (p.max_seq_len / ratio) : 0;
        std::string sub;
        if (!caches_[static_cast<size_t>(l)].init(p.window_size, p.head_dim,
                                                  ratio, max_pos, p.kv_dtype,
                                                  &sub)) {
            if (error) {
                *error = "layer " + std::to_string(l) + " KV 缓存: " + sub;
            }
            return false;
        }
    }

    // ---- 工作区 ----
    const size_t hcdim = static_cast<size_t>(p.hc_mult) * p.dim;
    stream_.assign(hcdim, 0.0f);
    pre_mix_.assign(static_cast<size_t>(p.hc_mult), 0.0f);
    pre_mix_next_.assign(static_cast<size_t>(p.hc_mult), 0.0f);
    collapsed_.assign(static_cast<size_t>(p.dim), 0.0f);
    normed_.assign(static_cast<size_t>(p.dim), 0.0f);
    row_buf_.assign(static_cast<size_t>(p.dim), 0.0f);

    // 每层的 compress_ratio 不同（0/2/1），所以每层要有独立的 BlockParams
    // 与独立工作区：压缩状态（index_k_table、compressor 的组内暂存）
    // 绝不能跨层复用，否则层间会串用彼此的 KV 状态。
    block_params_.resize(static_cast<size_t>(p.n_layers));
    block_workspaces_.resize(static_cast<size_t>(p.n_layers));
    for (int32_t l = 0; l < p.n_layers; ++l) {
        BlockParams bp = p.block;
        bp.attn.compress_ratio = ratios_of(l);
        bp.attn.index_topk = p.index_topk;
        bp.attn.layer_id = l;   // 仅用于诊断 dump 的文件名
        block_params_[static_cast<size_t>(l)] = bp;

        const int32_t ratio = ratios_of(l);
        const int64_t max_pos = (ratio > 0) ? (p.max_seq_len / ratio + 2) : 2;
        block_workspaces_[static_cast<size_t>(l)].reserve(bp, max_pos);
    }

    // ---- Engram 初始化 ----
    //
    // 三件事各自可失败而不影响整体：
    //   1. 哈希器：需要 GGUF 的 engram 元数据（在 part5 头部）
    //   2. 表：需要 per_layer_token_embd 张量（103 GiB，part5）
    //   3. 各层的 wkv/q_weight/k_weight（在各自分片里）
    // 任何一项缺失都只关掉 engram，不影响出 token。
    engram_params_.dim = p.dim;
    engram_params_.hc_mult = p.hc_mult;
    engram_params_.norm_eps = p.norm_eps;
    // 注入强度由调用方决定，默认 0（不注入），见 ModelParams 说明
    engram_params_.inject_scale = p.engram_inject_scale;

    // 便于扫描注入强度（DSV41_ENGRAM_SCALE）
    if (const char* es = std::getenv("DSV41_ENGRAM_SCALE")) {
        engram_params_.inject_scale = static_cast<float>(std::atof(es));
    }

    {
        std::string _hsub;
        const bool _hok = hasher_.build(loader, &_hsub);
        if (!_hok) {
            std::fprintf(stderr, "[ENGRAM] hasher 构建失败: %s\n", _hsub.c_str());
        } else {
            std::fprintf(stderr, "[ENGRAM] hasher 就绪: %s\n",
                         hasher_.describe().c_str());
        }
    }

    engram_weights_.resize(static_cast<size_t>(p.n_layers));
    if (p.disable_engram) {
        // 跳过全部 engram 加载，注入会被 valid() 拦住
        engram_ws_.reserve(engram_params_);
        token_ids_.assign(static_cast<size_t>(p.max_seq_len) + 1, 0);
        return true;
    }

        // ---- index_k_table 的跨层共享（官方 source_layer_of 静态映射）----
    //
    // 官方 model.py 的 indexer 有个 bug：owner 层只在压缩组完成时才发布
    // index_k，期间读层看到的是上一个 owner 的旧缓存。
    // 参照引擎 docs/1017-changes.md：
    //   "The SGLang port maps each layer to its source layer statically
    //    (source_layer_of in the DeepSeek-V4 memory pool), so it never had
    //    this bug and needs no change."
    //
    // 本模型（GGUF 实测）：
    //   own_k 层（有 indexer.attn_k.weight）      = 2 / 8 / 14 / 20
    //   读层（只有 indexer.attn_q_b + proj）      = 24 / 28 / 32 / 36
    //   读层静态映射到 owner 层 20。
    index_source_of_.assign(static_cast<size_t>(p.n_layers), -1);
    {
        static const int32_t kOwnK[] = {2, 8, 14, 20};
        static const int32_t kReaders[] = {24, 28, 32, 36};
        constexpr int32_t kOwner = 20;
        for (int32_t l : kOwnK) {
            if (l < p.n_layers) index_source_of_[static_cast<size_t>(l)] = l;
        }
        for (int32_t l : kReaders) {
            if (l < p.n_layers) {
                index_source_of_[static_cast<size_t>(l)] =
                    (kOwner < p.n_layers) ? kOwner : -1;
            }
        }
    }

    // ---- 压缩 KV cache 的跨层共享 ----
    //
    // 从实际日志发现：
    //   [COMP] ratio=1 compress_used=7 ... is_src=1
    //   [COMP] ratio=1 compress_used=7 ... is_src=0    ← 非 source 层
    //
    // 非 source 层的 compress_used > 0，但它自己的压缩缓存是空的
    // （写入只发生在 is_kv_source 层）。所以它会读到全零。
    //
    // 官方 model.py:776-779 所有 ratio>0 层都读 shared_attn.compress_kv，
    // 只有 owner 层写入。我们需要显式建立这个共享关系。
    //
    // ⚠️ 注意 ratio 匹配问题：
    //   本模型 kv_source 层是 2/8/14/20，其中 2/8/14 是 ratio=2，20 是 ratio=1。
    //   ratio 不同的层压缩长度不同（end_pos/ratio），共享同一张表会越界或读错。
    //   所以这里只共享给 **ratio 相同** 的非 source 层，源头选同 ratio 的最后一个 source。
    //
    //   具体：
    //     ratio=2 的非 source 层 -> 指向 layer 14（ratio=2 的最后一个 kv_source）
    //     ratio=1 的非 source 层 -> 指向 layer 20
    {
        // 按 ratio 找 owner
        int32_t owner2 = -1;   // ratio=2 的 owner
        int32_t owner1 = -1;   // ratio=1 的 owner
        for (int32_t l : {2, 8, 14, 20}) {
            if (l >= p.n_layers) continue;
            const int32_t r = ratios_of(l);
            if (r == 2) owner2 = l;
            else if (r == 1) owner1 = l;
        }
        for (int32_t l = 0; l < p.n_layers; ++l) {
            if (l >= static_cast<int32_t>(caches_.size())) break;
            const int32_t r = ratios_of(l);
            if (r <= 0) continue;
            // 是不是 kv_source 层（自己有 compressor）
            bool is_src = false;
            for (int32_t q : {2, 8, 14, 20}) {
                if (q == l) { is_src = true; break; }
            }
            if (is_src) continue;
            const int32_t owner = (r == 2) ? owner2 : ((r == 1) ? owner1 : -1);
            if (owner < 0 || owner == l ||
                owner >= static_cast<int32_t>(caches_.size())) {
                continue;
            }
            caches_[static_cast<size_t>(l)].share_compress_from(
                &caches_[static_cast<size_t>(owner)]);
            if (std::getenv("DSV41_COMP_DIAG") != nullptr) {
                std::fprintf(stderr,
                             "[CSHARE] layer=%d ratio=%d -> owner=%d shared=%d\n",
                             l, r, owner,
                             (int)caches_[static_cast<size_t>(l)]
                                 .compress_is_shared());
            }
        }
    }

    {
        int32_t _nvalid = 0;
        for (int32_t l = 0; l < p.n_layers; ++l) {
            std::string _esub;
            const bool _eok = load_engram_weights(
                loader, l, &engram_weights_[static_cast<size_t>(l)], &_esub,
                &gpu_store_);
            if (_eok &&
                engram_weights_[static_cast<size_t>(l)].valid()) {
                ++_nvalid;
            } else if (!_esub.empty()) {
                std::fprintf(stderr, "[ENGRAM] layer %d 权重加载失败: %s\n", l,
                             _esub.c_str());
            }
        }
        std::fprintf(stderr, "[ENGRAM] 权重就绪 %d 层（engram_layer_ids 应为 2 层）\n",
                     _nvalid);
    }

    // 表本体
    //
    // **必须给定缓存预算**。attach(…, 0) 的语义是「不限」，
    // 而这张表有 7.68 亿行 x 144 B = 103 GiB，
    // engram.cpp 会照这个尺寸 buffer_.assign()，直接申请 103 GiB 而失败
    // （表现为 0xC0000409 栈溢出/快速失败）。
    // 给 1 GiB 预算（约 745 万行 LRU），足够覆盖热区。
    if (const TensorRef* t = loader.find("per_layer_token_embd.weight")) {
        const uint8_t* base = loader.data(*t);
        int64_t rows = 0;
        if (t->shape.size() >= 2) rows = t->shape[1];
        std::fprintf(stderr,
                     "[ENGRAM] 表定位: base=%p rows=%lld budget=%lld MiB\n",
                     (const void*)base, (long long)rows,
                     (long long)((p.engram_cache_bytes > 0
                                      ? p.engram_cache_bytes
                                      : (1LL << 30)) >> 20));
        if (base && rows > 0) {
            // 缓存预算 = 可用物理内存 − (其它 + 专家) − 保留
            //
            // 只有这个余额能用来缓存 Engram —— 它绝不能挤掉专家权重的页。
            // 依据实测：模型 144.56 GiB（专家 138.8）+ Engram 表 103 GiB
            // = 247.6 GiB > 194 GiB 可用内存，两者会互相驱逐
            // （experts 在 708~1638 ms 之间跳，engram 2.3~45.7 ms 之间跳）。
            int64_t avail_phys = 0;
            {
                MEMORYSTATUSEX msx{};
                msx.dwLength = sizeof(msx);
                if (GlobalMemoryStatusEx(&msx)) {
                    avail_phys = static_cast<int64_t>(msx.ullAvailPhys);
                }
            }
            int64_t reserve = 160LL << 30;   // 专家 138.8 + 骨干 5.7 + OS/引擎
            if (const char* rg = std::getenv("DSV41_ENGRAM_RESERVE_GIB")) {
                const int64_t g = std::atoll(rg);
                if (g >= 0) reserve = g << 30;
            }
            const int64_t table_bytes = rows * 144;   // 每行 144 B（IQ4_NL, head_dim 256）
            int64_t budget = p.engram_cache_bytes > 0
                                 ? p.engram_cache_bytes
                                 : (avail_phys - reserve);
            if (budget > table_bytes) budget = table_bytes;

            // 内存不够时：**不缓存 Engram**，让它每次直接读存储层
            // （第 3/4/5/6 层：Optane / SSD / GGUF 文件 / 网络路径）。
            //
            // 不能把 budget 设成 0 —— attach(…, 0) 的语义是「不限」，
            // 会照 103 GiB 整表 buffer_.assign() 直接失败。
            // 所以给 1 MiB：能装约 7000 行，实际上等于不缓存，
            // 而每次查表都会落到 mmap 页上（再由 OS 决定是内存还是磁盘）。
            constexpr int64_t kNoCacheBytes = 1LL << 20;      // 1 MiB
            constexpr int64_t kMinUseful = 256LL << 20;       // 低于 256 MiB 就没意义
            bool engram_no_cache = false;
            if (budget < kMinUseful) {
                budget = kNoCacheBytes;
                engram_no_cache = true;
            }
            if (budget < kNoCacheBytes) budget = kNoCacheBytes;
            std::fprintf(stderr,
                         "[ENGRAM] 预算：可用 %.1f GiB − 预留 %.1f GiB = %.1f GiB"
                         "（表 %.1f GiB，占比 %.1f%%）\n",
                         avail_phys / 1073741824.0, reserve / 1073741824.0,
                         budget / 1073741824.0, table_bytes / 1073741824.0,
                         100.0 * static_cast<double>(budget) /
                             static_cast<double>(table_bytes));
            if (engram_no_cache) {
                std::fprintf(stderr,
                             "[ENGRAM] 内存不足 -> Engram 不做缓存（预算 %lld MiB），"
                             "每次查表直接读存储层（Optane/SSD/GGUF/网络）\n",
                             (long long)(budget >> 20));
            }
            std::string _asub;
            const bool ok_attach = engram_cache_.attach(base, rows, budget, &_asub);
            if (!ok_attach) {
                std::fprintf(stderr, "[ENGRAM] 表 attach 失败: %s\n", _asub.c_str());
            } else {
                std::fprintf(stderr, "[ENGRAM] 表 attach 成功\n");
            }
        } else {
            std::fprintf(stderr, "[ENGRAM] 表数据为空（base=%p rows=%lld）\n",
                         (const void*)base, (long long)rows);
        }
    } else {
        std::fprintf(stderr, "[ENGRAM] 找不到 per_layer_token_embd.weight —— engram 未启用\n");
    }

    engram_ws_.reserve(engram_params_);

    // ---- RAM 预热 ----
    //
    // 需求（用户原话）：
    //   「要主动让它提前把要算的移到 CPU 的缓存里面，不要在算的时候
    //    才从 DDR3 移进去，让算和移基本重合」
    //
    // mmap 只建虚拟映射，首次访问每页触发缺页中断从磁盘读。
    // 全量读一遍后所有页留在 Windows 的 standby list（文件缓存）里，
    // 后续访问不再走磁盘。
    // 实测：冷访问 50 ms/张量 -> 热访问 8 ms/张量。
    //
    // 代价：217 GiB 顺序读一遍，约 4 分钟（900 MB/s）。
    if (p.warm_up_ram) {
        const auto _tw = std::chrono::steady_clock::now();
        int64_t last_pct = -1;
        const int64_t warmed = loader.warm_up_all(
            [&](int64_t done, int64_t total, int32_t shard) {
                if (!p.warm_up_verbose || total <= 0) return;
                const int64_t pct = done * 100 / total;
                if (pct >= last_pct + 10) {
                    last_pct = pct;
                    const double sec =
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - _tw)
                            .count();
                    std::fprintf(stderr,
                                 "[预热] %3lld%%  分片 %d  %.1f / %.1f GiB  "
                                 "%.0f 秒\n",
                                 (long long)pct, shard,
                                 done / 1073741824.0, total / 1073741824.0,
                                 sec);
                }
            },
            // 预热上限（字节）。启动脚本按「可用内存 - 2 GB 余量」算好传进来；
            // 不设或 <=0 表示不封顶（危险，本机无页面文件时不要这么用）。
            [&]() -> int64_t {
                const char* g = std::getenv("DSV41_WARM_MAX_GIB");
                if (g == nullptr) return -1;
                const double gib = std::atof(g);
                return gib > 0.0 ? static_cast<int64_t>(gib * 1073741824.0) : -1;
            }());
        const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - _tw)
                               .count();
        if (p.warm_up_verbose) {
            std::fprintf(stderr, "[预热] 完成 %.1f GiB, %.0f 秒, %.2f GB/s\n",
                         warmed / 1073741824.0, sec, warmed / (sec * 1e9));
        }
    }

    // engram 工作区：必须在 forward 之前初始化（尺寸 = n_hash_cols*head_dim 等）
    //
    // 曾经因为一次误操作把这行删掉，导致 engram_ws_ 的 vector 尺寸为 0，
    // 层 1 侥幸能跑（读到了别处的内存），层 14 静默失效。
    engram_ws_.reserve(engram_params_);
    token_ids_.assign(static_cast<size_t>(p.max_seq_len) + 1, 0);

    return true;
}

int32_t Transformer::ratios_of(int32_t layer) {
    // kRatios 有 43 项，前 40 对应主层
    if (layer < 0 || layer >= 40) return 0;
    return kRatios[layer];
}


// ---------------------------------------------------------------------------
// 批量 prefill：n 个 token 一次前向，MoE 走专家并集
// ---------------------------------------------------------------------------
bool Transformer::forward_prefill_batch(const int32_t* tokens, int32_t n,
                                        int64_t pos0, float* logits_last,
                                        std::string* error) {
    if (!ready()) {
        if (error) *error = "未就绪";
        return false;
    }
    if (tokens == nullptr || n <= 0 || logits_last == nullptr) {
        if (error) *error = "forward_prefill_batch 参数为空";
        return false;
    }
    if (pos0 < 0 || pos0 + n > p_.max_seq_len) {
        if (error) *error = "forward_prefill_batch 位置越界";
        return false;
    }

    const int32_t hc = p_.hc_mult;
    const int32_t dim = p_.dim;
    const size_t hcdim = static_cast<size_t>(hc) * dim;

    // ---- 每个 token 的独立状态（层间复用，不按层复制）----
    std::vector<std::vector<float>> st(static_cast<size_t>(n));
    std::vector<std::vector<float>> pm(static_cast<size_t>(n));
    std::vector<std::vector<float>> pmn(static_cast<size_t>(n));
    std::vector<BlockWorkspace> bws(static_cast<size_t>(n));
    std::vector<std::vector<float>> moe_in(static_cast<size_t>(n));
    std::vector<std::vector<float>> moe_out(static_cast<size_t>(n));

    // ---- 1. embedding + token_ids ----
    for (int32_t t = 0; t < n; ++t) {
        if (!embedding_lookup(embed_, tokens[t], collapsed_.data(), &row_buf_)) {
            if (error) *error = "prefill: embedding 失败";
            return false;
        }
        st[static_cast<size_t>(t)].assign(hcdim, 0.0f);
        for (int32_t j = 0; j < hc; ++j) {
            std::memcpy(st[static_cast<size_t>(t)].data() +
                            static_cast<size_t>(j) * dim,
                        collapsed_.data(),
                        static_cast<size_t>(dim) * sizeof(float));
        }
        pm[static_cast<size_t>(t)].assign(static_cast<size_t>(hc), 0.0f);
        pmn[static_cast<size_t>(t)].assign(static_cast<size_t>(hc), 0.0f);
        make_identity_pre_mix(pm[static_cast<size_t>(t)].data(), hc);
        moe_in[static_cast<size_t>(t)].assign(static_cast<size_t>(dim), 0.0f);
        moe_out[static_cast<size_t>(t)].assign(static_cast<size_t>(dim), 0.0f);
        token_ids_[static_cast<size_t>(pos0 + t)] =
            hasher_.map_token(tokens[t]);
    }

    // 跨 token 共享的 index_k_table：统一用 token 0 的那张。
    // 注意：必须在 reserve() 之后取 —— 否则 vector 还是空的，data() 是 nullptr，
    // attention 会回落到「每个 token 自己的表」，导致只有 1 个位置有效
    // （层 20 写、24/28/32/36 读，读到的全是垃圾）。
    // 所以这里只声明，实际取在层循环里（见下）。

    // 逐层进度点（DSV41_PF_TRACE=1）：批量 prefill 要跑 40 层，
    // 出问题时必须能看出卡在第几层、哪一段，否则只能猜是不是卡死。
    static const bool kPfTrace = std::getenv("DSV41_PF_TRACE") != nullptr;

    // ---- 2. 逐层：pre_moe(逐token) -> moe_batch(一批) -> post_moe(逐token) ----
    for (int32_t l = 0; l < p_.n_layers; ++l) {
        const auto t_layer = std::chrono::steady_clock::now();
        // 逐层 attention 分段计时的起点（DSV41_PF_ATTN_PROF=1 时才用）。
        // STAGE_PROF 只在 forward_token 里打印，批量 prefill 没有等价输出，
        // 而「attention 的 8 个段各占多少」是 S3 批量化必须先知道的事。
        const BlockProfile _pf_bp0 = block_profile();
        if (kPfTrace) {
            std::fprintf(stderr, "[PF] layer %2d 前半开始\n", l);
            std::fflush(stderr);
        }
        auto& bp = block_params_[static_cast<size_t>(l)];
        auto& lw = layers_[static_cast<size_t>(l)];

        // ---- CED：decoder 层（l > L/2）prefill 只重放最后 n_win 个 token ----
        //
        // 官方 Tech Report §2.2 Causal Encoder-Decoder：
        //   * decoder 层的**全局（压缩）KV** 由 H_{L/2} 投影而来（C_l = H_{L/2}·W_l），
        //     对所有 prompt token 都便宜地得到
        //   * **滑窗 SWA** 仍按层用自己的隐状态，所以用 "Decoder SWA Bounded Replay"：
        //     只对最后 n_win 个 token 跑 decoder 层
        //   * 于是 prefill 复杂度 O(N·L) -> O(N·L/2 + n_win·L/2)
        // 边界：报告写的是 l > L/2（层 20 是边界层，仍全量跑，它是 kv_source）。
        static const bool kNoCed = std::getenv("DSV41_NO_CED") != nullptr;  // A/B 对照用
        const int32_t ced_half = p_.n_layers / 2;
        int32_t ced_t0 = 0;
        if (!kNoCed && l > ced_half) {
            ced_t0 = std::max<int32_t>(0, n - p_.window_size);
        }
        const int32_t ced_nt = n - ced_t0;

        // 共享 index 表：先让 token 0 的工作区按本层参数 reserve，再取指针
        bws[0].reserve(bp);
        float* shared_index_k = bws[0].index_k_table.empty()
                                    ? nullptr
                                    : bws[0].index_k_table.data();

        // index_k_table 的静态映射（与单 token 路径一致，只是表是共享的）
        bp.attn.index_source_layer = -1;
        bp.attn.index_source_table = shared_index_k;
        if (l < static_cast<int32_t>(index_source_of_.size())) {
            const int32_t src = index_source_of_[static_cast<size_t>(l)];
            if (src >= 0 && src < p_.n_layers) {
                bp.attn.index_source_layer = src;
            }
        }

        // ---- S1：attention 输入投影批量化 ----
        //
        // wq_a(6.6MB) / wq_b(27.5MB) / wkv(2.7MB) 合计 36.8 MB/层权重。
        // 逐 token 各读一遍；用 x-batched 内核读一遍算 n 个 token。
        // 输入是 rms_norm(hc_pre(stream, pre_mix), attn_norm)。
        //
        // 每条 CUDA 调用都查返回码：一旦前面出错，上下文会变成 sticky error，
        // 之后连 cudaMalloc 都会失败（上次就是这样，表现为"MoE 设备缓冲分配失败"）。
        std::vector<float> h_qr, h_q, h_kv;
        int32_t s1_nra = 0, s1_nrb = 0, s1_nrk = 0;
        {
            static const bool kS1 = std::getenv("DSV41_NO_S1") == nullptr;
            static int s1_dbg = 0;
            const auto& aw = lw.attn;
            const bool have_gpu = aw.wq_a.gpu != nullptr &&
                                  aw.wq_b.gpu != nullptr && aw.wkv.gpu != nullptr;
            // 内核只支持 Q8_0(8) 与 Q5_K(13)
            const bool types_ok = aw.wq_a.type_id == 8 && aw.wq_b.type_id == 13 &&
                                  aw.wkv.type_id == 8;
            const int32_t nr_a = static_cast<int32_t>(aw.wq_a.n_out);
            const int32_t nc_a = static_cast<int32_t>(aw.wq_a.n_in);
            const int32_t nr_b = static_cast<int32_t>(aw.wq_b.n_out);
            const int32_t nc_b = static_cast<int32_t>(aw.wq_b.n_in);
            const int32_t nr_k = static_cast<int32_t>(aw.wkv.n_out);
            const int32_t nc_k = static_cast<int32_t>(aw.wkv.n_in);
            const bool dims_ok = nc_a == dim && nc_b == nr_a && nc_k == dim;
            if (kPfTrace && l == 0 && s1_dbg < 2) {
                ++s1_dbg;
                std::fprintf(stderr,
                             "[S1] 探测 gpu=%d types=%d(type=%d/%d/%d) dims=%d"
                             "(n_in=%d/%d/%d dim=%d)\n",
                             have_gpu, types_ok, aw.wq_a.type_id, aw.wq_b.type_id,
                             aw.wkv.type_id, dims_ok, nc_a, nc_b, nc_k, dim);
                std::fflush(stderr);
            }
            if (kS1 && have_gpu && types_ok && dims_ok) {
                // 在权重所在卡上分配（上一层的共享专家会把设备留在另一张卡）
                (void)cudaSetDevice(aw.wq_a.gpu->device);
                std::vector<float> xin(static_cast<size_t>(n) * dim);
                std::vector<float> tmp(static_cast<size_t>(dim));
                for (int32_t t = 0; t < n; ++t) {
                    hc_pre(st[static_cast<size_t>(t)].data(), hc, dim,
                           pm[static_cast<size_t>(t)].data(), tmp.data());
                    rms_norm(tmp.data(), lw.attn_norm.data(),
                             xin.data() + static_cast<int64_t>(t) * dim, dim,
                             p_.norm_eps);
                }
                static float* d_xs = nullptr;
                static float* d_qr = nullptr;
                static float* d_q = nullptr;
                static float* d_kv = nullptr;
                static size_t cap = 0;
                const size_t need = static_cast<size_t>(n) * dim;
                if (cap < need) {
                    if (d_xs) (void)cudaFree(d_xs);
                    if (d_qr) (void)cudaFree(d_qr);
                    if (d_q) (void)cudaFree(d_q);
                    if (d_kv) (void)cudaFree(d_kv);
                    d_xs = d_qr = d_q = d_kv = nullptr;
                    cap = 0;
                    if (cudaMalloc(&d_xs, need * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&d_qr,
                                   static_cast<size_t>(n) * nr_a *
                                       sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&d_q,
                                   static_cast<size_t>(n) * nr_b *
                                       sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&d_kv,
                                   static_cast<size_t>(n) * nr_k *
                                       sizeof(float)) == cudaSuccess) {
                        cap = need;
                    } else {
                        if (kPfTrace && s1_dbg < 4) {
                            std::fprintf(stderr, "[S1] 分配失败: %s\n",
                                         cudaGetErrorString(cudaGetLastError()));
                            std::fflush(stderr);
                        }
                        if (d_xs) { (void)cudaFree(d_xs); d_xs = nullptr; }
                        if (d_qr) { (void)cudaFree(d_qr); d_qr = nullptr; }
                        if (d_q) { (void)cudaFree(d_q); d_q = nullptr; }
                        if (d_kv) { (void)cudaFree(d_kv); d_kv = nullptr; }
                    }
                }
                bool ok = cap >= need;
                cudaStream_t sx = matvec_stream();
                const char* stage = "upload";
                if (ok) {
                    ok = cudaMemcpyAsync(d_xs, xin.data(), need * sizeof(float),
                                         cudaMemcpyHostToDevice, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "wq_a";
                    ok = cuda::gemv_q8_0_batched(
                             static_cast<const cuda::BlockQ8_0G*>(
                                 aw.wq_a.gpu->device_ptr),
                             d_xs, d_qr, nr_a, nc_a, n, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "d2h_qr";
                    h_qr.assign(static_cast<size_t>(n) * nr_a, 0.0f);
                    ok = cudaMemcpyAsync(h_qr.data(), d_qr,
                                         h_qr.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "sync1";
                    ok = cudaStreamSynchronize(sx) == cudaSuccess;
                }
                if (ok) {
                    for (int32_t t = 0; t < n; ++t) {
                        rms_norm(h_qr.data() + static_cast<int64_t>(t) * nr_a,
                                 aw.q_norm.data(),
                                 h_qr.data() + static_cast<int64_t>(t) * nr_a,
                                 nr_a, p_.norm_eps);
                    }
                    stage = "h2d_qr";
                    ok = cudaMemcpyAsync(d_qr, h_qr.data(),
                                         h_qr.size() * sizeof(float),
                                         cudaMemcpyHostToDevice, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "wq_b";
                    ok = cuda::gemv_q5k_batched(
                             static_cast<const cuda::BlockQ5K*>(
                                 aw.wq_b.gpu->device_ptr),
                             d_qr, d_q, nr_b, nc_b, n, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "wkv";
                    ok = cuda::gemv_q8_0_batched(
                             static_cast<const cuda::BlockQ8_0G*>(
                                 aw.wkv.gpu->device_ptr),
                             d_xs, d_kv, nr_k, nc_k, n, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "d2h_out";
                    h_q.assign(static_cast<size_t>(n) * nr_b, 0.0f);
                    h_kv.assign(static_cast<size_t>(n) * nr_k, 0.0f);
                    ok = cudaMemcpyAsync(h_q.data(), d_q,
                                         h_q.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, sx) == cudaSuccess &&
                         cudaMemcpyAsync(h_kv.data(), d_kv,
                                         h_kv.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, sx) == cudaSuccess;
                }
                if (ok) {
                    stage = "sync2";
                    ok = cudaStreamSynchronize(sx) == cudaSuccess;
                }
                if (ok) {
                    for (int32_t t = 0; t < n; ++t) {
                        rms_norm(h_kv.data() + static_cast<int64_t>(t) * nr_k,
                                 aw.kv_norm.data(),
                                 h_kv.data() + static_cast<int64_t>(t) * nr_k,
                                 nr_k, p_.norm_eps);
                    }
                    s1_nra = nr_a;
                    s1_nrb = nr_b;
                    s1_nrk = nr_k;
                } else {
                    if (kPfTrace && s1_dbg < 6) {
                        ++s1_dbg;
                        std::fprintf(stderr, "[S1] 失败于 %s: %s（回落逐 token）\n",
                                     stage, cudaGetErrorString(cudaGetLastError()));
                        std::fflush(stderr);
                    }
                    h_qr.clear();
                    h_q.clear();
                    h_kv.clear();
                }
            }
        }
        const bool s1_ready =
            s1_nra > 0 && !h_qr.empty() && !h_q.empty() && !h_kv.empty();

        // 共享的 MoE 工作区（配置与单 token 路径的 ffn_ws 一致）
        MoeWorkspace batch_ws;
        batch_ws.expert_stream =
            use_expert_stream_ ? &expert_stream_ : nullptr;
        if (!multi_streams_.empty()) {
            batch_ws.expert_streams.reserve(multi_streams_.size());
            for (auto& sp : multi_streams_) batch_ws.expert_streams.push_back(sp.get());
        } else if (use_expert_stream_) {
            batch_ws.expert_streams.push_back(&expert_stream_);
        }
        batch_ws.sharded = sharded_.ready() ? &sharded_ : nullptr;
        batch_ws.last_layer = l;
        batch_ws.expert_cache = expert_cache_.ready() ? &expert_cache_ : nullptr;
        batch_ws.heat = &heat_;
        if (resident_.ready()) batch_ws.resident_pool = &resident_;

        // ---- S3：attention 批量化（DSV41_ATTN_BATCH=1 才走，默认关）----
        //
        // 三段式，与 S1/S2 同构：
        //   A) 逐 token：attention 的输入 = rms_norm(hc_pre(stream, premix))
        //   B) 一批：attn_forward_batch 一次算 n 个 token（批量 KV 写入 +
        //      因果分块注意力 + 输出投影）
        //   C) 逐 token：hc_post(attn) + FFN 前半
        static const bool kAttnBatch = [] {
            const char* v = std::getenv("DSV41_ATTN_BATCH");
            return v != nullptr && v[0] != '0' && v[0] != 0;
        }();

        // 逐 token 的 attention 上下文（批量路径要用，逐 token 路径只是顺带填）
        std::vector<AttnBatchToken> ab_tok(static_cast<size_t>(n));
        std::vector<AttnCompressState> ab_cst(static_cast<size_t>(n));

        // ---- A) 逐 token：engram + attention 输入 ----
        for (int32_t t = ced_t0; t < n; ++t) {
            const int64_t pos = pos0 + t;
            auto& s = st[static_cast<size_t>(t)];
            if (kPfTrace) {
                std::fprintf(stderr, "[PF] layer %2d tok %d 循环开始\n", l, t);
                std::fflush(stderr);
            }
            // engram 注入（只有 engram_layer_ids 里的层有）
            if (engram_weights_[static_cast<size_t>(l)].valid()) {
                if (kPfTrace) {
                    std::fprintf(stderr, "[PF] layer %2d tok %d engram begin\n", l, t);
                    std::fflush(stderr);
                }
                const auto _et0 = std::chrono::steady_clock::now();
                (void)engram_inject_token(
                    engram_weights_[static_cast<size_t>(l)], engram_params_,
                    s.data(), hasher_, &engram_cache_, token_ids_.data(), pos,
                    &engram_ws_, nullptr);
                block_profile().engram_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _et0).count();
                if (kPfTrace) {
                    std::fprintf(stderr, "[PF] layer %2d tok %d engram end\n", l, t);
                    std::fflush(stderr);
                }
                // engram 注入后立刻 dump（定位分叉用；layer 1 是第一个 engram 层）
                if (const char* abdir = std::getenv("DSV41_AB_LAYERS_DIR")) {
                    if (t == n - 1) {
                        char path[512];
                        std::snprintf(path, sizeof(path), "%s/prefill_eng_L%02d.bin",
                                      abdir, l);
                        if (FILE* f = std::fopen(path, "wb")) {
                            std::fwrite(s.data(), sizeof(float),
                                        static_cast<size_t>(hc) *
                                            static_cast<size_t>(dim), f);
                            std::fclose(f);
                        }
                    }
                }
            }
            std::string sub;
            auto& w = bws[static_cast<size_t>(t)];
            // per-token 工作区必须配齐到与单 token 路径一致（见本文件
            // forward_token 里那段）。只挂 expert_stream/last_layer 不够：
            // MoE 找不到 expert_streams / sharded / expert_cache / heat /
            // resident_pool 时会退化成 CPU 或直接卡住。
            w.ffn_ws.expert_stream =
                use_expert_stream_ ? &expert_stream_ : nullptr;
            {
                auto& v = w.ffn_ws.expert_streams;
                v.clear();
                if (!multi_streams_.empty()) {
                    v.reserve(multi_streams_.size());
                    for (auto& sp : multi_streams_) v.push_back(sp.get());
                } else if (use_expert_stream_) {
                    v.push_back(&expert_stream_);
                }
            }
            w.ffn_ws.sharded = sharded_.ready() ? &sharded_ : nullptr;
            w.ffn_ws.expert_cache =
                expert_cache_.ready() ? &expert_cache_ : nullptr;
            w.ffn_ws.heat = &heat_;
            if (resident_.ready()) w.ffn_ws.resident_pool = &resident_;
            w.ffn_ws.last_layer = l;
            if (kPfTrace) {
                std::fprintf(stderr, "[PF] layer %2d pre tok %d begin\n", l, t);
                std::fflush(stderr);
            }
            // attention 的输入：residual / mhc mixes / hc_pre / attn_norm
            if (!block_forward_attn_in(lw, bp, s.data(),
                                       pm[static_cast<size_t>(t)].data(), &w,
                                       &sub)) {
                if (error) {
                    *error = "prefill layer " + std::to_string(l) +
                             " attn_in: " + sub;
                }
                return false;
            }
            if (kPfTrace) {
                std::fprintf(stderr, "[PF] layer %2d pre tok %d end\n", l, t);
                std::fflush(stderr);
            }
            ab_tok[static_cast<size_t>(t)].x = w.norm_out.data();
            ab_tok[static_cast<size_t>(t)].out = w.sub_out.data();
            ab_tok[static_cast<size_t>(t)].ws = &w.attn_ws;
            make_attn_compress_state(lw, bp, &w, &ab_cst[static_cast<size_t>(t)]);
            ab_tok[static_cast<size_t>(t)].comp =
                (bp.attn.compress_ratio > 0)
                    ? &ab_cst[static_cast<size_t>(t)] : nullptr;
        }

        // ---- B) attention：批量（S3）或逐 token（默认）----
        std::string asub;
        if (kAttnBatch) {
            AttnBatchInputs bin;
            if (s1_ready) {
                bin.qr = h_qr.data() + static_cast<int64_t>(ced_t0) * s1_nra;
                bin.q = h_q.data() + static_cast<int64_t>(ced_t0) * s1_nrb;
                bin.kv = h_kv.data() + static_cast<int64_t>(ced_t0) * s1_nrk;
            }
            // 预投影改由 bin 传，AttnParams 里的三个指针必须清空
            bp.attn.pre_qr = nullptr;
            bp.attn.pre_q = nullptr;
            bp.attn.pre_kv = nullptr;
            const auto _ta = std::chrono::steady_clock::now();
            const bool ok = attn_forward_batch(
                lw.attn, bp.attn, ab_tok.data() + ced_t0, ced_nt,
                pos0 + ced_t0,
                &caches_[static_cast<size_t>(l)], bin, &attn_batch_ws_, &asub);
            block_profile().attn_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _ta).count();
            if (!ok) {
                if (error) {
                    *error = "prefill layer " + std::to_string(l) +
                             " attn_batch: " + asub;
                }
                return false;
            }
            // 本层产出的 topk 供后续层复用（per-token 语义不变）
            for (int32_t t = ced_t0; t < n; ++t) {
                auto& cst = ab_cst[static_cast<size_t>(t)];
                if (cst.out_topk_width > 0) {
                    auto& w = bws[static_cast<size_t>(t)];
                    w.shared_topk = cst.out_topk;
                    w.shared_topk_width = cst.out_topk_width;
                }
            }
        } else {
            for (int32_t t = ced_t0; t < n; ++t) {
                auto& w = bws[static_cast<size_t>(t)];
                // S1：挂上本 token 那一段预投影（未启用则 nullptr，走原路径）
                if (s1_ready) {
                    bp.attn.pre_qr =
                        h_qr.data() + static_cast<int64_t>(t) * s1_nra;
                    bp.attn.pre_q =
                        h_q.data() + static_cast<int64_t>(t) * s1_nrb;
                    bp.attn.pre_kv =
                        h_kv.data() + static_cast<int64_t>(t) * s1_nrk;
                } else {
                    bp.attn.pre_qr = nullptr;
                    bp.attn.pre_q = nullptr;
                    bp.attn.pre_kv = nullptr;
                }
                auto* cst = ab_tok[static_cast<size_t>(t)].comp;
                const auto _ta = std::chrono::steady_clock::now();
                const bool ok = attn_forward_token(
                    lw.attn, bp.attn, w.norm_out.data(), pos0 + t,
                    &caches_[static_cast<size_t>(l)], &w.attn_ws,
                    w.sub_out.data(), &asub, cst);
                block_profile().attn_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - _ta).count();
                if (!ok) {
                    if (error) {
                        *error = "prefill layer " + std::to_string(l) +
                                 " attn tok " + std::to_string(t) + ": " + asub;
                    }
                    return false;
                }
                if (cst != nullptr && cst->out_topk_width > 0) {
                    w.shared_topk = cst->out_topk;
                    w.shared_topk_width = cst->out_topk_width;
                }
            }
        }

        // ---- C) 逐 token：hc_post(attn) + FFN 前半 -> MoE 输入 ----
        for (int32_t t = ced_t0; t < n; ++t) {
            auto& s = st[static_cast<size_t>(t)];
            std::string sub;
            auto& w = bws[static_cast<size_t>(t)];
            if (!block_forward_attn_out(lw, bp, s.data(), &w, &sub)) {
                if (error) {
                    *error = "prefill layer " + std::to_string(l) +
                             " attn_out: " + sub;
                }
                return false;
            }
            std::memcpy(moe_in[static_cast<size_t>(t)].data(),
                        w.norm_out.data(),
                        static_cast<size_t>(dim) * sizeof(float));
        }


        // ---- MoE：默认逐 token；DSV41_ENABLE_S2=1 才走专家并集 ----
        if (kPfTrace) {
            std::fprintf(stderr, "[PF] layer %2d 前半完成，进 MoE 段\n", l);
            std::fflush(stderr);
        }
        //
        // 回退路径刻意用**每个 token 自己的 bws[t].ffn_ws**，与单 token 主路径
        // 完全同构。之前是拿每层新建的共享 batch_ws 去调 moe_forward_token，
        // 实测第 0 层 530 秒都不结束（GPU 6~18%、温度 36°C、显存恒定），
        // 根因未定位，所以先走这条确定能跑通的路。
        static const bool kS2Batch = [] {
            const char* v = std::getenv("DSV41_ENABLE_S2");
            return v != nullptr && v[0] != '0' && v[0] != 0;
        }();
        static const bool kMoEAb = std::getenv("DSV41_MOE_AB") != nullptr;
        {
            auto _t = std::chrono::steady_clock::now();
            std::string me;
            bool batch_done = false;
            if (kS2Batch) {
                // 打包成 [n][dim] 连续缓冲
                std::vector<float> in_cat(static_cast<size_t>(n) * dim);
                std::vector<float> out_cat(static_cast<size_t>(n) * dim, 0.0f);
                for (int32_t t = ced_t0; t < n; ++t) {
                    std::memcpy(
                        in_cat.data() + static_cast<int64_t>(t) * dim,
                        moe_in[static_cast<size_t>(t)].data(),
                        static_cast<size_t>(dim) * sizeof(float));
                }
                if (moe_forward_batch(
                        lw.ffn, bp.ffn,
                        in_cat.data() + static_cast<int64_t>(ced_t0) * dim,
                        dim, ced_nt, &batch_ws,
                        out_cat.data() + static_cast<int64_t>(ced_t0) * dim,
                        dim, &me,
                        /*include_shared=*/false)) {
                    // 共享专家逐 token 由这里加，用**该 token 自己的** ffn_ws，
                    // 与单 token 路径完全同构。交给 moe_forward_batch 用共享
                    // batch_ws 做会挂死（实测 expert_forward 第一次调用就不返回）。
                    for (int32_t t = ced_t0; t < n; ++t) {
                        auto& w = bws[static_cast<size_t>(t)];
                        std::memcpy(
                            w.sub_out.data(),
                            out_cat.data() + static_cast<int64_t>(t) * dim,
                            static_cast<size_t>(dim) * sizeof(float));
                        // 共享专家的权重可能不在当前设备上。
                        //
                        // gpu_swiglu_ffn 用的是**当前设备**的流，而双卡时
                        // gpu_store_ 会把张量分卡放置。权重在卡 1、流在卡 0，
                        // 就会发出跨设备的访存 -> 实测挂死在第一个共享专家
                        // （单卡不复现，因为只有一张卡）。
                        // 所以按权重所在设备切卡，做完再切回来。
                        int32_t dev_prev = -1;
                        (void)cudaGetDevice(&dev_prev);
                        const int32_t dev_w =
                            (lw.ffn.shared.gate.gpu != nullptr)
                                ? lw.ffn.shared.gate.gpu->device
                                : dev_prev;
                        if (kPfTrace) {
                            std::fprintf(stderr,
                                         "[PF] 共享专家(调用方) layer %d tok %d "
                                         "begin dev_prev=%d dev_w=%d\n",
                                         l, t, dev_prev, dev_w);
                            std::fflush(stderr);
                        }
                        if (dev_w >= 0 && dev_w != dev_prev) {
                            (void)cudaSetDevice(dev_w);
                        }
                        const bool sh_ok = expert_forward(
                            lw.ffn.shared, bp.ffn,
                            moe_in[static_cast<size_t>(t)].data(), &w.ffn_ws,
                            w.ffn_ws.down_out.data(), &me);
                        // 实验：**不**恢复设备。
                        //
                        // gpu_swiglu_ffn 会把当前设备留在权重所在的卡上，
                        // 而后续 engram / attention 的权重也在同一张卡，
                        // 它们其实依赖这个"残留"状态。之前强行恢复成卡0，
                        // 结果第 1 层 engram 的 matvec_quant 直接挂住。
                        if (kPfTrace) {
                            int32_t dn = -1;
                            (void)cudaGetDevice(&dn);
                            std::fprintf(stderr,
                                         "[PF] 共享专家后 设备=%d（不恢复，原 %d）\n",
                                         dn, dev_prev);
                            std::fflush(stderr);
                        }
                        if (!sh_ok) {
                            if (error) {
                                *error = "prefill layer " + std::to_string(l) +
                                         " 共享专家 tok " +
                                         std::to_string(t) + ": " + me;
                            }
                            return false;
                        }
                        if (kPfTrace) {
                            std::fprintf(stderr,
                                         "[PF] 共享专家(调用方) layer %d tok %d end\n",
                                         l, t);
                            std::fflush(stderr);
                        }
                        for (int32_t i = 0; i < dim; ++i) {
                            w.sub_out[static_cast<size_t>(i)] +=
                                w.ffn_ws.down_out[static_cast<size_t>(i)];
                        }
                    }
                    // 同运行内 A/B：并集结果 vs 逐 token 结果。
                    //
                    // 跨运行比较没意义（l2 会随环境漂），而这里两者吃的是
                    // 完全相同的输入 moe_in[t]，所以差异只能来自算法本身。
                    // DSV41_MOE_AB=1 打开；只用于验证，默认不走。
                    if (kMoEAb) {
                        double worst = 0.0;
                        int32_t worst_t = -1, worst_i = -1;
                        for (int32_t t = ced_t0; t < n; ++t) {
                            MoeWorkspace tmp;
                            tmp.reserve(bp.ffn);
                            auto& src = bws[static_cast<size_t>(t)].ffn_ws;
                            tmp.expert_stream = src.expert_stream;
                            tmp.expert_streams = src.expert_streams;
                            tmp.sharded = src.sharded;
                            tmp.expert_cache = src.expert_cache;
                            tmp.heat = src.heat;
                            tmp.resident_pool = src.resident_pool;
                            tmp.last_layer = l;
                            std::vector<float> ref(
                                static_cast<size_t>(dim), 0.0f);
                            std::string e_ab;
                            if (!moe_forward_token(
                                    lw.ffn, bp.ffn,
                                    moe_in[static_cast<size_t>(t)].data(), &tmp,
                                    ref.data(), &e_ab)) {
                                std::fprintf(stderr,
                                             "[AB] layer %d tok %d 逐 token 失败: %s\n",
                                             l, t, e_ab.c_str());
                                break;
                            }
                            auto& got = bws[static_cast<size_t>(t)].sub_out;
                            for (int32_t i = 0; i < dim; ++i) {
                                const double d =
                                    std::fabs(static_cast<double>(
                                                  got[static_cast<size_t>(i)]) -
                                              static_cast<double>(
                                                  ref[static_cast<size_t>(i)]));
                                if (d > worst) {
                                    worst = d;
                                    worst_t = t;
                                    worst_i = i;
                                }
                            }
                        }
                        std::fprintf(stderr,
                                     "[AB] layer %d 并集 vs 逐token 最大差 %.4e "
                                     "(tok=%d idx=%d)\n",
                                     l, worst, worst_t, worst_i);
                        std::fflush(stderr);
                    }

                    // 探针：共享专家做完后，分别在两张卡上各做一次最小
                    // CUDA 往返（malloc + memsetAsync + streamSync）。
                    // 目的：区分「整张卡的上下文被挂住」和「只有 attention 挂」。
                    if (kPfTrace) {
                        int32_t dp = -1;
                        (void)cudaGetDevice(&dp);
                        std::fprintf(stderr, "[PF] 探针 当前设备=%d\n", dp);
                        for (int32_t d = 0; d < 2; ++d) {
                            if (cudaSetDevice(d) != cudaSuccess) {
                                std::fprintf(stderr, "[PF] 探针 dev%d setDevice 失败\n", d);
                                std::fflush(stderr);
                                continue;
                            }
                            float* pb = nullptr;
                            cudaError_t e = cudaMalloc(&pb, 256);
                            std::fprintf(stderr, "[PF] 探针 dev%d malloc=%s\n", d,
                                         cudaGetErrorString(e));
                            std::fflush(stderr);
                            if (e == cudaSuccess) {
                                e = cudaMemsetAsync(pb, 0, 256, matvec_stream());
                                std::fprintf(stderr, "[PF] 探针 dev%d memset=%s\n", d,
                                             cudaGetErrorString(e));
                                std::fflush(stderr);
                                e = cudaStreamSynchronize(matvec_stream());
                                std::fprintf(stderr, "[PF] 探针 dev%d sync=%s\n", d,
                                             cudaGetErrorString(e));
                                std::fflush(stderr);
                                (void)cudaFree(pb);
                            }
                        }
                        (void)cudaSetDevice(dp);
                        std::fprintf(stderr, "[PF] 探针 结束\n");
                        std::fflush(stderr);
                    }
                    // 计算区的所有权在本层最后一步这里结束
                    if (batch_ws.resident_pool != nullptr) {
                        batch_ws.resident_pool->release_compute_zone();
                    }
                    batch_done = true;
                } else {
                    // 并集路径不可用 -> 回退逐 token。
                    // 这是设计好的路径，不是异常：moe_forward_batch 现在已经
                    // 不再自己递归回退（拿同一个 ws 递归调 moe_forward_token
                    // 会卡死），回退的责任交回调用方。
                    if (kPfTrace) {
                        std::fprintf(stderr,
                                     "[PF] layer %2d 并集不可用，回退逐 token：%s\n",
                                     l, me.c_str());
                        std::fflush(stderr);
                    }
                    if (error) error->clear();
                }
            }
            if (!batch_done) {
                for (int32_t t = ced_t0; t < n; ++t) {
                    if (kPfTrace) {
                        std::fprintf(stderr,
                                     "[PF] layer %2d tok %d moe begin\n", l, t);
                        std::fflush(stderr);
                    }
                    auto& w = bws[static_cast<size_t>(t)];
                    if (!moe_forward_token(
                            lw.ffn, bp.ffn,
                            moe_in[static_cast<size_t>(t)].data(), &w.ffn_ws,
                            w.sub_out.data(), &me)) {
                        if (error) {
                            *error = "prefill layer " + std::to_string(l) +
                                     " moe tok " + std::to_string(t) + ": " + me;
                        }
                        return false;
                    }
                    if (kPfTrace) {
                        std::fprintf(stderr,
                                     "[PF] layer %2d tok %d moe end\n", l, t);
                        std::fflush(stderr);
                    }
                }
            }
            block_profile().moe_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _t).count();
        }

        // ---- 后半段（逐 token）----
        for (int32_t t = ced_t0; t < n; ++t) {
            const int64_t pos = pos0 + t;
            auto& s = st[static_cast<size_t>(t)];
            std::string sub;
            auto& w = bws[static_cast<size_t>(t)];
            if (!block_forward_post_moe(lw, bp, s.data(),
                                        pm[static_cast<size_t>(t)].data(),
                                        pmn[static_cast<size_t>(t)].data(), pos,
                                        &caches_[static_cast<size_t>(l)], &w,
                                        &sub)) {
                if (error) *error = "prefill layer " + std::to_string(l) + " post: " + sub;
                return false;
            }
            std::memcpy(pm[static_cast<size_t>(t)].data(),
                        pmn[static_cast<size_t>(t)].data(),
                        static_cast<size_t>(hc) * sizeof(float));
        }

        // ---- 逐层隐状态 dump（DSV41_AB_LAYERS_DIR=<目录> 时开启）----
        //
        // 用途：定位 forward_prefill_batch（批量）与 forward_token（逐 token）在
        // 哪一层开始分叉。实测两者在同一因果上下文上的最终 logits 差 32%，
        // argmax 都不同 —— 所以必须逐层比，而不是只看最后。
        //
        // 只 dump 最后一个 token（t = n-1，位置 pos0+n-1），因为逐 token 路径
        // 那边比的是同一个位置。
        if (const char* abdir = std::getenv("DSV41_AB_LAYERS_DIR")) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/prefill_L%02d.bin", abdir, l);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(st[static_cast<size_t>(n - 1)].data(),
                            sizeof(float),
                            static_cast<size_t>(hc) * static_cast<size_t>(dim), f);
                std::fclose(f);
            }
            std::snprintf(path, sizeof(path), "%s/prefill_pm_L%02d.bin", abdir, l);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(pm[static_cast<size_t>(n - 1)].data(), sizeof(float),
                            static_cast<size_t>(hc), f);
                std::fclose(f);
            }
        }
        // 逐层 attention 分段（DSV41_PF_ATTN_PROF=1）
        //
        // 与 forward_token 的 [STAGE] 同构，只是粒度是「一层 × 一批 n 个 token」。
        // 用来回答「批量 attention 该先批哪一段」——不看数字就动手只能猜。
        static const bool kAttnProf =
            std::getenv("DSV41_PF_ATTN_PROF") != nullptr;
        if (kAttnProf) {
            const BlockProfile& a2 = block_profile();
            auto d2 = [&](double BlockProfile::*f) { return a2.*f - _pf_bp0.*f; };
            const double lms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_layer).count();
            std::fprintf(stderr,
                         "[AFP] L%02d 层 %8.1f ms  n=%d | attn %8.1f "
                         "(qr %.1f q %.1f kv %.1f rope %.1f wr %.1f "
                         "comp %.1f core %.1f wo %.1f)\n",
                         l, lms, n, d2(&BlockProfile::attn_ms),
                         d2(&BlockProfile::attn_qr_ms),
                         d2(&BlockProfile::attn_q_ms),
                         d2(&BlockProfile::attn_kv_ms),
                         d2(&BlockProfile::attn_rope_ms),
                         d2(&BlockProfile::attn_write_ms),
                         d2(&BlockProfile::attn_comp_ms),
                         d2(&BlockProfile::attn_core_ms),
                         d2(&BlockProfile::attn_wo_ms));
            std::fflush(stderr);
        }
        // 逐层**全段**剖面（DSV41_PF_SEG=1）：把 moe 的构成也打出来。
        // AFP 只打了 attention 的 8 段；n=200 时 attn 只占 ~20%，
        // 剩下 80% 在 MoE / hc / norm 里，必须能看见它们才能继续优化。
        static const bool kPfSeg =
            std::getenv("DSV41_PF_SEG") != nullptr;
        if (kPfSeg) {
            const BlockProfile& a3 = block_profile();
            auto d3 = [&](double BlockProfile::*f) { return a3.*f - _pf_bp0.*f; };
            const double lms3 = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_layer).count();
            std::fprintf(stderr,
                         "[PFSEG] L%02d %8.1f ms n=%d | attn %7.1f moe %7.1f "
                         "(route %.1f shared %.1f experts %.1f glue %.1f) "
                         "hc_pre %.1f hc_post %.1f norm %.1f mix %.1f "
                         "head %.1f engram %.1f\n",
                         l, lms3, n, d3(&BlockProfile::attn_ms),
                         d3(&BlockProfile::moe_ms), d3(&BlockProfile::moe_route_ms),
                         d3(&BlockProfile::moe_shared_ms),
                         d3(&BlockProfile::moe_experts_ms),
                         d3(&BlockProfile::moe_glue_ms),
                         d3(&BlockProfile::hc_pre_ms), d3(&BlockProfile::hc_post_ms),
                         d3(&BlockProfile::norm_ms), d3(&BlockProfile::mix_ms),
                         d3(&BlockProfile::head_ms), d3(&BlockProfile::engram_ms));
            std::fflush(stderr);
        }
        if (kPfTrace) {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_layer).count();
            std::fprintf(stderr, "[PF] layer %2d/%d  %9.1f ms  n=%d\n", l,
                         p_.n_layers, ms, n);
            std::fflush(stderr);
        }
    }

    // ---- 3. 只有最后一个 token 需要 collapse + norm + head ----
    {
        const int32_t t = n - 1;
        auto& s = st[static_cast<size_t>(t)];
        hc_pre(s.data(), hc, dim, pm[static_cast<size_t>(t)].data(),
               collapsed_.data());
        rms_norm(collapsed_.data(), output_norm_.data(), normed_.data(), dim,
                 p_.norm_eps);
        if (!lm_head(head_, normed_.data(), logits_last, &row_buf_)) {
            if (error) *error = "prefill: lm_head 失败";
            return false;
        }
    }
    return true;
}

bool Transformer::forward_token(int32_t token_id, int64_t pos, float* logits,
                                std::string* error) {
    if (!ready() || !logits) {
        if (error) *error = "未就绪";
        return false;
    }
    if (pos < 0 || pos >= p_.max_seq_len) {
        if (error) *error = "位置越界";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 分段计时的起点快照（DSV41_STAGE_PROF=1 时在末尾打印本 token 的增量）
    static const bool kStageProf =
        (std::getenv("DSV41_STAGE_PROF") != nullptr);
    const BlockProfile _toprof0 = block_profile();

    // ---- 1. 嵌入 ----
    if (!embedding_lookup(embed_, token_id, collapsed_.data(), &row_buf_)) {
        if (error) *error = "embedding 失败";
        return false;
    }

    // ---- 2. 扩成 hc_mult 条副本 ----
    for (int32_t j = 0; j < p_.hc_mult; ++j) {
        std::memcpy(stream_.data() + static_cast<size_t>(j) * p_.dim,
                    collapsed_.data(),
                    static_cast<size_t>(p_.dim) * sizeof(float));
    }

    // ---- 3. one-hot pre_mix ----
    make_identity_pre_mix(pre_mix_.data(), p_.hc_mult);

    // ---- CED 探针：decoder 层的 KV 从 H_{L/2} 投影（DSV41_CED_KV=1）----
    //
    // 官方技术报告 §2.2 CED（Causal Encoder-Decoder, inspired by YoCo）：
    //   "For the upper half layers (i.e., the decoder, l > L/2), the KV entries are
    //    not derived from their respective hidden states H_l. Instead, they are
    //    projected directly from the hidden state of the (L/2)-th layer, H_{L/2}"
    //   -> C_l = H_{L/2} · W^KV_l
    //
    // 本引擎原实现是每层用自己的隐状态算 KV。这个开关用来验证 CED 是否成立：
    // 打开后，l >= L/2 的层改用 H_{L/2} 过本层的 wkv + kv_norm，注入 pre_kv。
    //
    // 近似说明：H_{L/2} 在本实现里是 hc_mult 条副本，这里取**平均**折叠成 dim 维
    // （不是用 learned 的 hc_pre）。若 CED 真成立，即便用这个近似也应该看到
    // 质量的显著变化；若毫无变化，说明 CED 不是本 checkpoint 的行为。
    static const bool kCedKv = std::getenv("DSV41_CED_KV") != nullptr;
    const int32_t ced_half = p_.n_layers / 2;
    std::vector<float> ced_h20;
    std::vector<float> ced_col;
    std::vector<float> ced_kv;
    std::vector<float> ced_kvn;
    std::vector<float> ced_scratch;
    int32_t ced_head_dim = 0;
    if (kCedKv && p_.n_layers > 1) {
        ced_head_dim = static_cast<int32_t>(
            layers_[static_cast<size_t>(ced_half)].attn.wkv.n_out);
        ced_h20.assign(static_cast<size_t>(p_.hc_mult) * p_.dim, 0.0f);
        ced_col.assign(static_cast<size_t>(p_.dim), 0.0f);
        ced_kv.assign(static_cast<size_t>(ced_head_dim), 0.0f);
        ced_kvn.assign(static_cast<size_t>(ced_head_dim), 0.0f);
        block_params_[static_cast<size_t>(0)].attn.pre_kv = nullptr;
    }

    // ---- 4. 逐层 ----
    for (int32_t l = 0; l < p_.n_layers; ++l) {
        // Engram：在 Block 之前注入残差流（官方 model.py 的顺序）
        //
        // 只有 engram_layer_ids 里的层（1、14）有 engram 权重；
        // 缺少 part5 时 engram_cache_ 不可用，注入会被静默跳过。
        if (l == 1 || l == 14) {
        }
        if (std::getenv("DSV41_ENGRAM_STATS") && l == 14) {
            static int c14 = 0;
            if (c14 < 3) {
                std::fprintf(stderr,
                             "[ECALL] l=%d valid=%d pos=%lld wsEmbed=%zu wsHash=%zu\n",
                             l, (int)engram_weights_[static_cast<size_t>(l)].valid(),
                             (long long)pos, engram_ws_.embed_buf.size(),
                             engram_ws_.hash_ids.size());
                ++c14;
            }
        }
        if (engram_weights_[static_cast<size_t>(l)].valid()) {
            // 压缩后的 token 序列（含当前 token）
            token_ids_[static_cast<size_t>(pos)] =
                hasher_.map_token(token_id);
            // 计时：engram_ms 之前在 block_forward.hpp 里声明后从未赋值，
            // 导致 STAGE_PROF 打印的 `engram 0.0` 是假数据。
            const auto _et0 = std::chrono::steady_clock::now();
            (void)engram_inject_token(
                engram_weights_[static_cast<size_t>(l)], engram_params_,
                stream_.data(), hasher_, &engram_cache_, token_ids_.data(),
                pos, &engram_ws_, nullptr);
            // engram 注入后立刻 dump（与批量路径那份对称）
            if (const char* abdir = std::getenv("DSV41_AB_LAYERS_DIR")) {
                char path[512];
                std::snprintf(path, sizeof(path), "%s/token_eng_L%02d.bin",
                              abdir, l);
                if (FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(stream_.data(), sizeof(float),
                                static_cast<size_t>(p_.hc_mult) *
                                    static_cast<size_t>(p_.dim), f);
                    std::fclose(f);
                }
            }
            block_profile().engram_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _et0)
                    .count();
        }

        std::string sub;
        // 把专家流挂到本层 FFN 工作区（为空则走 CPU）
        block_workspaces_[static_cast<size_t>(l)].ffn_ws.expert_stream =
            use_expert_stream_ ? &expert_stream_ : nullptr;
        // 多卡：把每卡的流挂进去，moe_forward 会按专家 ID 分流
        {
            auto& v = block_workspaces_[static_cast<size_t>(l)]
                          .ffn_ws.expert_streams;
            v.clear();
            if (!multi_streams_.empty()) {
                v.reserve(multi_streams_.size());
                for (auto& sp : multi_streams_) {
                    v.push_back(sp.get());
                }
            }
        }
        // 六层调度：把调度器与层号挂进工作区，让 MoE 前向能查到分层
        block_workspaces_[static_cast<size_t>(l)].ffn_ws.sharded =
            sharded_.ready() ? &sharded_ : nullptr;
        block_workspaces_[static_cast<size_t>(l)].ffn_ws.last_layer = l;
        block_workspaces_[static_cast<size_t>(l)].ffn_ws.expert_cache =
            expert_cache_.ready() ? &expert_cache_ : nullptr;
        block_workspaces_[static_cast<size_t>(l)].ffn_ws.heat = &heat_;
        if (resident_.ready()) {
            block_workspaces_[static_cast<size_t>(l)].ffn_ws.resident_pool =
                &resident_;
        }

        // index_k_table 的静态映射（见 load() 里的说明）。
        //
        // 读层（24/28/32/36）不能用自己的表 —— 那张表是空的，
        // 因为它们的 indexer 只有 q 投影，没有 k 投影（own_k=False）。
        // 必须读 owner 层（20）写好的表。
        {
            auto& bp = block_params_[static_cast<size_t>(l)];
            bp.attn.index_source_table = nullptr;
            bp.attn.index_source_layer = -1;
            if (l < static_cast<int32_t>(index_source_of_.size())) {
                const int32_t src = index_source_of_[static_cast<size_t>(l)];
                if (src >= 0 && src < p_.n_layers) {
                    bp.attn.index_source_layer = src;
                    // own_k 层用自己的表（nullptr 表示用本层的）
                    if (src != l) {
                        bp.attn.index_source_table =
                            block_workspaces_[static_cast<size_t>(src)]
                                .index_k_table.data();
                    }
                }
            }
        }

        // ---- CED：decoder 层的 KV 从 H_{L/2} 投影 ----
        if (kCedKv) {
            auto& bp_a = block_params_[static_cast<size_t>(l)].attn;
            if (l >= ced_half && !ced_h20.empty()) {
                for (int32_t d = 0; d < p_.dim; ++d) ced_col[static_cast<size_t>(d)] = 0.0f;
                for (int32_t j = 0; j < p_.hc_mult; ++j) {
                    const float* src =
                        ced_h20.data() + static_cast<size_t>(j) * p_.dim;
                    for (int32_t d = 0; d < p_.dim; ++d) {
                        ced_col[static_cast<size_t>(d)] += src[d];
                    }
                }
                const float inv = 1.0f / static_cast<float>(p_.hc_mult);
                for (int32_t d = 0; d < p_.dim; ++d) {
                    ced_col[static_cast<size_t>(d)] *= inv;
                }
                if (matvec_quant(layers_[static_cast<size_t>(l)].attn.wkv,
                                 ced_col.data(), ced_kvn.data(), &ced_scratch)) {
                    rms_norm(ced_kvn.data(),
                             layers_[static_cast<size_t>(l)].attn.kv_norm.data(),
                             ced_kv.data(), ced_head_dim, p_.norm_eps);
                    bp_a.pre_kv = ced_kv.data();
                }
            } else {
                bp_a.pre_kv = nullptr;
            }
        }

        if (!block_forward_token(layers_[static_cast<size_t>(l)],
                                 block_params_[static_cast<size_t>(l)],
                                 stream_.data(), pre_mix_.data(),
                                 pre_mix_next_.data(), pos,
                                 &caches_[static_cast<size_t>(l)],
                                 &block_workspaces_[static_cast<size_t>(l)],
                                 &sub)) {
            if (error) *error = "layer " + std::to_string(l) + ": " + sub;
            return false;
        }
        std::memcpy(pre_mix_.data(), pre_mix_next_.data(),
                    static_cast<size_t>(p_.hc_mult) * sizeof(float));

        // CED：第 L/2 层结束时把隐状态存成 H_{L/2}（decoder 层的 KV 用它）
        if (kCedKv && l == ced_half - 1 && !ced_h20.empty()) {
            std::memcpy(ced_h20.data(), stream_.data(),
                        sizeof(float) * static_cast<size_t>(p_.hc_mult) *
                            static_cast<size_t>(p_.dim));
        }

        // ---- 逐层隐状态 dump（与 forward_prefill_batch 里那份对称）----
        // 见批量路径里的说明：用来定位两条路径从哪一层开始分叉。
        if (const char* abdir = std::getenv("DSV41_AB_LAYERS_DIR")) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/token_L%02d.bin", abdir, l);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(stream_.data(), sizeof(float),
                            static_cast<size_t>(p_.hc_mult) *
                                static_cast<size_t>(p_.dim), f);
                std::fclose(f);
            }
            std::snprintf(path, sizeof(path), "%s/token_pm_L%02d.bin", abdir, l);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(pre_mix_.data(), sizeof(float),
                            static_cast<size_t>(p_.hc_mult), f);
                std::fclose(f);
            }
        }

        // ---- 逐层诊断（DSV41_LAYER_DIAG=1 时开启）----
        //
        // 打印 4 条残差副本的 norm、两两余弦、以及本层的变化率，
        // 用来判断是「某层内部出错」还是「层间状态传递出错」。
        if (std::getenv("DSV41_LAYER_DIAG") != nullptr) {
            const int32_t hc = p_.hc_mult;
            const int32_t dm = p_.dim;
            double nrm[8] = {0};
            bool bad = false;
            for (int32_t j = 0; j < hc && j < 8; ++j) {
                const float* src = stream_.data() +
                                   static_cast<int64_t>(j) * dm;
                double ss = 0.0;
                for (int32_t d = 0; d < dm; ++d) {
                    const double v = src[d];
                    if (!std::isfinite(v)) bad = true;
                    ss += v * v;
                }
                nrm[j] = std::sqrt(ss);
            }
            // 副本两两余弦
            double cos01 = 0.0, cos23 = 0.0;
            {
                const float* a = stream_.data();
                const float* b = stream_.data() + dm;
                const float* c = stream_.data() + 2 * dm;
                const float* e = stream_.data() + 3 * dm;
                double ab = 0.0, cd = 0.0;
                for (int32_t d = 0; d < dm; ++d) {
                    ab += static_cast<double>(a[d]) * b[d];
                    cd += static_cast<double>(c[d]) * e[d];
                }
                cos01 = (nrm[0] > 0 && nrm[1] > 0)
                            ? ab / (nrm[0] * nrm[1]) : 0.0;
                cos23 = (nrm[2] > 0 && nrm[3] > 0)
                            ? cd / (nrm[2] * nrm[3]) : 0.0;
            }
            std::fprintf(stderr,
                         "[LD] L%02d norm=[%.3f %.3f %.3f %.3f] "
                         "cos01=%+.4f cos23=%+.4f pre=[%.3f %.3f %.3f %.3f]%s\n",
                         l, nrm[0], nrm[1], nrm[2], nrm[3], cos01, cos23,
                         pre_mix_[0], pre_mix_[1], pre_mix_[2], pre_mix_[3],
                         bad ? " BAD" : "");
        }
    }

    // ---- 5. 折叠回单条（用最后一层 FFN 产出的 pre_mix）----
    {
        auto c0 = std::chrono::steady_clock::now();
        hc_pre(stream_.data(), p_.hc_mult, p_.dim, pre_mix_.data(),
               collapsed_.data());
        auto c1 = std::chrono::steady_clock::now();
        block_profile().collapse_ms +=
            std::chrono::duration<double, std::milli>(c1 - c0).count();
    }

    // ---- 6. output_norm ----
    {
        auto n0 = std::chrono::steady_clock::now();
        rms_norm(collapsed_.data(), output_norm_.data(), normed_.data(), p_.dim,
                 p_.norm_eps);
        auto n1 = std::chrono::steady_clock::now();
        block_profile().head_ms +=
            std::chrono::duration<double, std::milli>(n1 - n0).count();
    }

    // ---- 7. LM head ----
    {
        auto h0 = std::chrono::steady_clock::now();
        const bool ok = lm_head(head_, normed_.data(), logits, &row_buf_);
        auto h1 = std::chrono::steady_clock::now();
        block_profile().head_ms +=
            std::chrono::duration<double, std::milli>(h1 - h0).count();
        if (!ok) {
            if (error) *error = "lm_head 失败";
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    elapsed_ += std::chrono::duration<double>(t1 - t0).count();

    if (kStageProf) {
        const BlockProfile& a = block_profile();
        auto d = [&](double BlockProfile::*f) { return a.*f - _toprof0.*f; };
        const double tot = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr,
                     "[STAGE] pos=%lld 总计 %.1f ms\n"
                     "  attn      %.1f  (qr %.1f q %.1f kv %.1f rope %.1f "
                     "wr %.1f comp %.1f core %.1f wo %.1f)\n"
                     "  moe       %.1f  (route %.1f shared %.1f experts %.1f glue %.1f)\n"
                     "  mhc       mix %.1f sink %.1f pre %.1f post %.1f\n"
                     "  norm      %.1f   engram %.1f   head %.1f   collapse %.1f\n",
                     (long long)pos, tot,
                     d(&BlockProfile::attn_ms), d(&BlockProfile::attn_qr_ms),
                     d(&BlockProfile::attn_q_ms), d(&BlockProfile::attn_kv_ms),
                     d(&BlockProfile::attn_rope_ms), d(&BlockProfile::attn_write_ms),
                     d(&BlockProfile::attn_comp_ms), d(&BlockProfile::attn_core_ms),
                     d(&BlockProfile::attn_wo_ms),
                     d(&BlockProfile::moe_ms), d(&BlockProfile::moe_route_ms),
                     d(&BlockProfile::moe_shared_ms), d(&BlockProfile::moe_experts_ms),
                     d(&BlockProfile::moe_glue_ms),
                     d(&BlockProfile::mix_ms), d(&BlockProfile::sinkhorn_ms),
                     d(&BlockProfile::hc_pre_ms), d(&BlockProfile::hc_post_ms),
                     d(&BlockProfile::norm_ms), d(&BlockProfile::engram_ms),
                     d(&BlockProfile::head_ms), d(&BlockProfile::collapse_ms));
    }
    ++forwards_;

    // 热区动态刷新：每 N 个 token 按最新热度重排
    if (refresh_.ready()) {
        maybe_refresh_hot_zone();
    }
    return true;
}

int32_t Transformer::warm_resident_from_heat() {
    if (!resident_.ready()) return 0;
    if (!heat_.warmed_up()) return 0;

    // fetch 回调：给定 (layer, expert, tag)，从 mmap 取该专家的张量切片
    auto fetch = [this](int32_t layer, int32_t expert, int32_t tag,
                        const void** src, int64_t* bytes) -> bool {
        const MoeWeights& mw = layers_[static_cast<size_t>(layer)].ffn;
        const QuantWeight* w = nullptr;
        switch (tag) {
            case 0: w = &mw.gate_exps; break;
            case 1: w = &mw.up_exps; break;
            case 2: w = &mw.down_exps; break;
            default: return false;
        }
        if (!w->data || w->n_out <= 0) return false;
        const int64_t n_exp = p_.block.ffn.n_experts;
        if (n_exp <= 0) return false;
        const int64_t rpe = w->n_out / n_exp;
        const int64_t rb = w->row_bytes();
        if (rpe <= 0 || rb <= 0) return false;
        if (expert < 0 || expert >= n_exp) return false;

        *bytes = rpe * rb;
        *src = w->data + static_cast<int64_t>(expert) * rpe * rb;
        return true;
    };

    // 能装多少个专家：单专家 3 槽
    const int32_t total_slots =
        static_cast<int32_t>(resident_.describe().empty() ? 0 : 0);
    (void)total_slots;

    // 由池自己决定能装多少（装不下时 ensure 返回 nullptr）
    const int32_t loaded = resident_.warm_from_heat(heat_, fetch, 100000);

    if (loaded > 0) {
        expert_stream_.set_resident_pool(&resident_);
    }

    // 热区动态刷新：每 N 个 token 按最新热度重排。
    // 默认关闭（DSV41_REFRESH_TOKENS 不设或 0），需显式开启。
    if (const char* rt = std::getenv("DSV41_REFRESH_TOKENS")) {
        const int32_t n = std::atoi(rt);
        if (n > 0) {
            ExpertResidentRefresher::Config rc;
            rc.every_tokens = n;
            rc.swap_ratio = 2.0;
            rc.max_swaps = 32;
            // 总槽位数从池的配置来（池本身没暴露 hot_slots）
            rc.total_slots = resident_.hot_zone_slots();
            refresh_.init(rc);
        }
    }
    return loaded;
}

bool Transformer::maybe_refresh_hot_zone() {
    if (!refresh_.ready()) return false;
    if (!resident_.ready()) return false;

    // fetch 回调与 warm_resident_from_heat 相同
    auto fetch = [this](int32_t layer, int32_t expert, int32_t tag,
                        const void** src, int64_t* bytes) -> bool {
        if (layer < 0 || layer >= static_cast<int32_t>(layers_.size())) {
            return false;
        }
        const MoeWeights& mw = layers_[static_cast<size_t>(layer)].ffn;
        const QuantWeight* w = nullptr;
        switch (tag) {
            case 0: w = &mw.gate_exps; break;
            case 1: w = &mw.up_exps; break;
            case 2: w = &mw.down_exps; break;
            default: return false;
        }
        if (!w->data || w->n_out <= 0) return false;
        const int64_t n_exp = p_.block.ffn.n_experts;
        if (n_exp <= 0) return false;
        const int64_t rpe = w->n_out / n_exp;
        const int64_t rb = w->row_bytes();
        if (rpe <= 0 || rb <= 0) return false;
        if (expert < 0 || expert >= n_exp) return false;
        *bytes = rpe * rb;
        *src = w->data + static_cast<int64_t>(expert) * rpe * rb;
        return true;
    };

    std::string rerr;
    const int32_t n =
        refresh_.on_token_end(&resident_, heat_, fetch, &rerr);
    (void)n;
    return n > 0;
}

bool Transformer::prefill(const std::vector<int32_t>& prompt,
                          std::string* error) {
    if (!ready()) {
        if (error) *error = "未就绪";
        return false;
    }
    if (static_cast<int64_t>(prompt.size()) > p_.max_seq_len) {
        if (error) *error = "prompt 超过 max_seq_len";
        return false;
    }
    std::vector<float> scratch(static_cast<size_t>(p_.vocab_size), 0.0f);
    for (size_t i = 0; i < prompt.size(); ++i) {
        if (!forward_token(prompt[i], static_cast<int64_t>(i),
                           scratch.data(), error)) {
            return false;
        }
    }
    return true;
}

bool Transformer::generate(const std::vector<int32_t>& prompt,
                           int32_t n_generate, const SampleConfig& cfg,
                           uint64_t seed, std::vector<int32_t>* out,
                           std::string* error) {

    // 教师强制序列（可选）。文件里是空格/换行分隔的 token id。
    force_tokens_.clear();
    if (const char* ft = std::getenv("DSV41_FORCE_TOKENS")) {
        if (FILE* f = std::fopen(ft, "r")) {
            int32_t v = 0;
            while (std::fscanf(f, "%d", &v) == 1) force_tokens_.push_back(v);
            std::fclose(f);
            std::fprintf(stderr, "[FORCE] 载入 %zu 个强制 token\n",
                         force_tokens_.size());
        } else {
            std::fprintf(stderr, "[FORCE] 打不开 %s\n", ft);
        }
    }

    if (!ready() || !out) {
        if (error) *error = "未就绪";
        return false;
    }
    if (prompt.empty()) {
        if (error) *error = "prompt 为空";
        return false;
    }

    out->clear();

    std::vector<float> logits(static_cast<size_t>(p_.vocab_size), 0.0f);
    Rng rng(seed);

    // ---- prefill ----
    int64_t pos = 0;
    for (size_t i = 0; i < prompt.size(); ++i, ++pos) {
        if (!forward_token(prompt[i], pos, logits.data(), error)) return false;
    }

    // ---- 逐 token 生成 ----
    // 注意：prefill 的最后一个 token 已经产出 logits，直接采样
    const int32_t n_recent_max = 64;
    std::vector<int32_t> recent;

    for (int32_t g = 0; g < n_generate; ++g) {

        // 用最近生成的 token 做 repetition penalty。
        //
        // 已生成序列 = prompt + out，总长 = prompt.size() + g。
        // 取最后 n_recent_max 个，下标不能为负。
        recent.clear();
        const int32_t total = static_cast<int32_t>(prompt.size()) + g;
        const int32_t from = std::max(0, total - n_recent_max);
        for (int32_t i = from; i < total; ++i) {
            const int32_t t =
                (i < static_cast<int32_t>(prompt.size()))
                    ? prompt[static_cast<size_t>(i)]
                    : (*out)[static_cast<size_t>(
                          i - static_cast<int32_t>(prompt.size()))];
            recent.push_back(t);
        }

        // recent.data() 在空 vector 时是 nullptr；有些采样实现不接受空指针，
        // 统一传 nullptr + 0 长度，由 sample 自己判断。
        if (std::getenv("DSV41_POS_TRACE") != nullptr) {
            int32_t am = 0;
            float amv = logits[0];
            for (int32_t vi = 1; vi < p_.vocab_size; ++vi) {
                const float v = logits[static_cast<size_t>(vi)];
                if (v > amv) {
                    amv = v;
                    am = vi;
                }
            }
            // top-5 的跨度，反映分布锐度（越接近 0 越平坦）
            float t5[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
            for (int32_t vi = 0; vi < p_.vocab_size; ++vi) {
                const float v = logits[static_cast<size_t>(vi)];
                for (int32_t k = 0; k < 5; ++k) {
                    if (v > t5[k]) {
                        for (int32_t q = 4; q > k; --q) t5[q] = t5[q - 1];
                        t5[k] = v;
                        break;
                    }
                }
            }
            std::fprintf(stderr, "[POS] g=%d pos=%lld top=%d logit=%.4f span5=%.4f\n",
                         g, (long long)pos, am, amv, t5[0] - t5[4]);

            // 与 llama.cpp 的 refgen 对齐的 top-K 输出：
            //   TOP <step> <id>:<logit> ...
            // refgen 的 step 就是从 0 数第几个生成 token，和这里的 g 一致。
            {
                constexpr int kK = 5;
                int32_t bi[kK] = {0, 0, 0, 0, 0};
                float bv[kK] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                for (int32_t vi = 0; vi < p_.vocab_size; ++vi) {
                    const float v = logits[static_cast<size_t>(vi)];
                    for (int32_t k = 0; k < kK; ++k) {
                        if (v > bv[k]) {
                            for (int32_t q = kK - 1; q > k; --q) {
                                bv[q] = bv[q - 1];
                                bi[q] = bi[q - 1];
                            }
                            bv[k] = v;
                            bi[k] = vi;
                            break;
                        }
                    }
                }
                std::fprintf(stderr, "TOP %d", g);
                for (int32_t k = 0; k < kK; ++k) {
                    std::fprintf(stderr, " %d:%.6f", bi[k], (double)bv[k]);
                }
                std::fprintf(stderr, "\n");
            }
        }

        int32_t next =
            sample(logits.data(), p_.vocab_size, cfg, rng,
                   recent.empty() ? nullptr : recent.data(),
                   static_cast<int32_t>(recent.size()));

        // ---- 教师强制（DSV41_FORCE_TOKENS=<文件>）----
        //
        // 把外部给定的 token 序列逐步喂回去，而不是用自己采样的结果。
        // 作用：KV cache 始终留在参照轨迹上，于是「第 g 步算得对不对」
        // 与「前面累积的误差」解耦。
        //
        // 配合 DSV41_POS_TRACE=1 可以拿到每步的 TOP-k，和参照引擎逐位对比。
        //
        // 若本步的 top-1 与强制 token 不同，打一行 MISMATCH 便于统计。
        if (g < static_cast<int32_t>(force_tokens_.size())) {
            const int32_t want = force_tokens_[static_cast<size_t>(g)];
            int32_t am = 0;
            for (int32_t vi = 1; vi < p_.vocab_size; ++vi) {
                if (logits[static_cast<size_t>(vi)] >
                    logits[static_cast<size_t>(am)]) {
                    am = vi;
                }
            }
            std::fprintf(stderr, "[FORCE] g=%d want=%d top1=%d %s\n", g, want,
                         am, (am == want) ? "OK" : "MISMATCH");
            next = want;
        }

        if (next < 0 || next >= p_.vocab_size) {
            if (error) {
                *error = "采样返回越界 token " + std::to_string(next);
            }
            return false;
        }
        out->push_back(next);

        // 喂回去继续（最后一个不需要再前向）
        if (g + 1 < n_generate) {
            if (!forward_token(next, pos, logits.data(), error)) return false;
            ++pos;
        }
    }

    // ---- 常驻池统计（DSV41_POOL_STATS=1 时打印）----
    //
    // 用来算 decode 的专家命中率：moe.experts 占 515/861 ms（60%），
    // 命中 ~0.19 ms/专家、未命中 ~4.7 ms/专家，所以命中率是第一手优化依据。
    if (std::getenv("DSV41_POOL_STATS") != nullptr) {
        std::fprintf(stderr, "[POOLSTATS] resident_:\n%s\n",
                     resident_.describe().c_str());
        for (size_t i = 0; i < resident_pools_.size(); ++i) {
            if (resident_pools_[i]) {
                std::fprintf(stderr, "[POOLSTATS] per-card pool %zu:\n%s\n", i,
                             resident_pools_[i]->describe().c_str());
            }
        }
    }
    return true;
}

}  // namespace dsv41