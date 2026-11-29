// ============================================================================
// transformer.cpp
// ============================================================================
#include "transformer.hpp"

#include "block_forward.hpp"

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

        ResidentConfig rc;
        rc.device = expert_dev;
        rc.slot_bytes = 4LL << 20;   // 4 MiB / 槽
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
        constexpr int64_t kSlotBytes = 3LL << 20;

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
            });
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
    return true;
}

}  // namespace dsv41