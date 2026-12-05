// ============================================================================
// transformer.hpp —— 完整前向：embed -> 40 层 Block -> head -> token
//
// 严格对齐官方 model.py 的 Transformer.forward（行 1245-1277）：
//
//   h = embed(input_ids)                          [dim]
//   h = h.unsqueeze(2).repeat(1,1,hc_mult,1)      [hc_mult, dim]
//   main_hiddens = []
//   pre_mix = make_identity_pre_mix(h, hc_mult)   one-hot
//   for i, layer in enumerate(self.layers):
//       if layer.engram:
//           h = layer.engram(h, hashes, mask)
//       if i in target_layer_ids:
//           main_hiddens.append(h.mean(dim=2))    MTP 抽头
//       h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
//   h = layer.hc_pre(h, pre_mix)                  ← 注意用的是**最后返回的** pre_mix
//   logits = head(norm(h))
//   output_ids = sample(logits, temperature)
//
// ★ 最后一行的细节：`h = layer.hc_pre(h, pre_mix)` 里的 `layer` 是
//   循环变量残留（Python 的作用域），实际就是最后一层的 hc_pre。
//   所以最后一层的折叠用的是**最后一层 FFN 产出的 pre_mix**。
//
// Engram 未实现在本文件（留待后续），当前跳过 engram 层。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <memory>
#include <vector>

#include "block_forward.hpp"
#include "engram_forward.hpp"
#include "expert_stream.hpp"
#include "engram_hash.hpp"
#include "engram.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "kv_cache.hpp"
#include "layer_pipeline.hpp"
#include "linear.hpp"
#include "sampling.hpp"
#include "expert_cache.hpp"
#include "expert_heat.hpp"
#include "expert_resident_refresh.hpp"
#include "expert_resident.hpp"
#include "sharded_moe.hpp"

namespace dsv41 {

/// 整个模型的运行配置
struct ModelParams {
    int32_t vocab_size = 129280;
    int32_t dim = 5120;
    int32_t n_layers = 40;
    int32_t hc_mult = 4;
    float norm_eps = 1e-20f;
    float hc_eps = 1e-6f;
    int32_t hc_sinkhorn_iters = 20;
    int32_t head_dim = 512;
    int32_t window_size = 128;
    int32_t index_topk = 512;   // CSA2 indexer 的 top-k
    int64_t max_seq_len = 4096;      // 本实现的实际上限（受内存约束）

    BlockParams block;

    /// KV 精度
    KvDtype kv_dtype = KvDtype::F32;

    /// 用哪些 GPU 常驻权重。空表示纯 CPU（默认，保证测试可复现）。
    std::vector<int32_t> gpu_devices;
    /// 每卡保留显存量（字节），对应「保留显存量」设置，默认 0
    int64_t gpu_reserved_bytes = 0;

    /// 六层存储配置。
    ///
    /// enable_tiering 为 false（默认）时完全不上调度，
    /// 行为与之前逐字节一致，保证已有测试可复现。
    /// 为 true 时会建 PlacementPlan 并按 (layer,expert) 查层/查卡。
    /// 载入完成后是否把所有张量的 mmap 页读进系统文件缓存（RAM）。
    ///
    /// 理由：mmap 只建虚拟映射，首次访问每页触发一次缺页中断从磁盘读。
    /// 实测单专家 IQ1_S 张量冷访问 50 ms，页热后 8 ms。
    ///
    /// 代价：把 217 GiB 顺序读一遍，约 4 分钟（900 MB/s）。
    /// RAM 256 GB 装得下，但 Windows 的 standby list 可回收，
    /// 所以预热后应避免再分配大块内存。
    bool warm_up_ram = false;

    /// 预热时是否打印进度
    bool warm_up_verbose = true;

    bool enable_tiering = false;
    StorageConfig storage;

    /// engram 表的 LRU 缓存预算（字节）。
    /// 表本体 103 GiB（7.68 亿行 x 144 B），不能全进内存。
    /// 0 表示用默认 1 GiB（约 745 万行）。
    int64_t engram_cache_bytes = 0;

    /// 完全禁用 engram（即使 part5 存在也不加载权重）。
    /// 用于 A/B 对比，确认 engram 是否真的影响了输出。
    bool disable_engram = false;

    /// 启动时实测每张卡的 H2D 带宽（字节/秒）。
    /// 空表示不探测，此时所有张量自动选卡。
    ///
    /// 用户明确要求「多卡时自动请求带宽」，因为本机链路会因
    /// 接触不良降级，标称 Gen 号不可信。
    bool probe_device_bandwidth = true;

    /// 常驻权重是否放到**高带宽**卡（默认 false = 放低带宽卡）。
    ///
    /// 默认按用户要求：常驻放低带宽（不消耗搬运带宽）。
    /// 但实测发现低带宽卡的**显存内 GEMV 也慢 3.5 倍**，
    /// 所以这个方向需要用数据检验。打开本开关做对照。
    bool resident_on_high_bw = false;

    /// 三区方案的 m 值（专家个数）。
    ///
    /// 槽位划分（n = 总槽位）：
    ///   [0, n-2m)      热专家，常驻
    ///   [n-2m, n-m)    当前 token 需要的，算完卸载
    ///   [n-m, n)       预取，在计算区工作时提前装入
    ///
    /// 0 表示不分三区（旧的全局 LRU）。
    /// m 太小 -> 计算区槽位少，专家零散放，无法成批搬运，带宽浪费
    /// m 太大 -> 热区被压缩，热专家命中率下降
    int32_t resident_zone_m = 0;

    /// 是否把**流式**专家分到多张卡（默认 false）。
    ///
    /// 实测：开启后单 token 从 1.95 s 退化到 70 s（慢 47 倍），
    /// 因为每个专家要切 CUDA 上下文且无法跨卡并行。
    /// 「专家拆到不同卡」由常驻权重（GpuWeightStore 角色分卡）实现，
    /// 不需要让流式路径也分卡。
    /// 流式专家是否分到多卡（每卡一个 ExpertStream）。
  ///
  /// 用户要求：常驻权重全放低带宽卡，两卡的剩余显存都给专家。
  /// 双卡时默认启用，专家按 (layer,eid) 哈希分到两卡，
  /// 同一专家永远落在同一卡（常驻池按卡建索引，绑定必须稳定）。
  ///
  /// 同层专家可能分散在两卡：代价是每层拷 20 KB 的 x 和 20 KB 结果，
  /// 40 层合计 1.6 MB/token，相对 1582 MiB 的专家权重可忽略。
  bool expert_split_across_gpus = true;

    /// 专家常驻池的显存预算（字节）。0 表示不启用。
    ///
    /// 与 GpuWeightStore 共用同一张卡，所以要在它之后创建，
    /// 用掉剩余显存。命中时跳过 H2D，实测单专家 1.1 ms -> 0.4 ms。
    int64_t expert_resident_bytes = 0;

    /// 专家热缓存。默认关闭。
    ///
    /// 开启后：最近用过的专家留在显存，token 之间复用；
    /// 同时启用投机预取（用上一层的路由预测下一层）。
    ///
    /// 每卡预算由 expert_cache_bytes_per_unit 决定，默认 2 GiB。
    bool enable_expert_cache = false;
    int64_t expert_cache_bytes_per_unit = 2LL << 30;

    /// engram 注入强度。默认 0 = 不注入。
    ///
    /// GGUF 的 engram_gate 语义未确认（四列量级差 50 倍、
    /// 中位数低到 1e-10，不符合官方 q*k 乘积的特征），
    /// 所以在拿到权威转换脚本前默认关闭，避免污染输出。
    /// 设 1.0 可启用当前实现。
    /// engram 注入强度。1.0 = 正常注入（官方无条件注入，见 engram_forward.hpp
    /// 里 EngramParams::inject_scale 的说明）。
    float engram_inject_scale = 1.0f;
};

/// 推理引擎
class Transformer {
public:
    Transformer() = default;

    /// 载入全部层（非常慢，会解压所有 F32 小权重；专家按需切）。
    ///
    /// 只预载 attention + norm + mHC + gate 权重；
    /// 专家权重保持 mmap 视图，按需反量化。
    bool load(const GgufLoader& loader, const ModelParams& p,
              std::string* error = nullptr);

    [[nodiscard]] bool ready() const noexcept { return layers_.size() > 0; }

    /// 一步前向：给定 token id 与位置，返回 logits。
    ///
    /// token_id: 当前 token
    /// pos:      位置（0 起步）
    /// logits:   输出，长度 vocab_size
    bool forward_token(int32_t token_id, int64_t pos, float* logits,
                       std::string* error = nullptr);

    /// 批量 prefill：一次吃 n 个 token，返回最后一个 token 的 logits。
    ///
    /// 与逐 token 调 forward_token 的区别只在 MoE 那一段：n 个 token 的路由
    /// 归并成「专家并集」，每个专家的权重只搬一次（原来每 token 搬一次）。
    /// 数值上只有累加分组不同（相对误差 1e-7 量级，远小于量化误差）。
    ///
    /// 验收方式：比 **logits**，不要比生成的 token 序列 —— 后者在 temp=0 下
    /// 每次运行都不一样（既有问题，与本函数无关）。
    bool forward_prefill_batch(const int32_t* tokens, int32_t n, int64_t pos0,
                               float* logits_last,
                               std::string* error = nullptr);

    /// 完整生成：从 prompt 出 token。
    ///
    /// prompt:     输入的 token id 序列
    /// n_generate: 生成多少个 token
    /// cfg:        采样配置
    /// out:        输出 token（包含 prompt 之后新生成的）
    bool generate(const std::vector<int32_t>& prompt, int32_t n_generate,
                  const SampleConfig& cfg, uint64_t seed,
                  std::vector<int32_t>* out, std::string* error = nullptr);

    /// 预热：把 prompt 逐 token 喂进去，只为填 KV 缓存
    bool prefill(const std::vector<int32_t>& prompt, std::string* error = nullptr);

    [[nodiscard]] const ModelParams& params() const noexcept { return p_; }
    [[nodiscard]] const BlockWeights& layer(int32_t i) const {
        return layers_[static_cast<size_t>(i)];
    }

    /// 六层调度（诊断用）
    [[nodiscard]] const ShardedMoE& sharded() const noexcept { return sharded_; }

    /// 专家热度表（诊断用）
    [[nodiscard]] const ExpertHeat& expert_heat() const noexcept {
        return heat_;
    }

    /// 按当前热度把剩余显存填满专家。
    ///
    /// 用户要求：先按角色分卡，剩下的显存填满专家，
    /// 优先填充被换走概率小的（热专家）。
    ///
    /// 需要先跑过若干 token 让 heat_ 有统计，否则返回 0。
    int32_t warm_resident_from_heat();

    /// 按当前热度重排热区（每个 token 结束时可能调用）。
    /// 返回换入的专家数。
    bool maybe_refresh_hot_zone();

    /// 第 l 层的 MoE 权重（诊断用）
    [[nodiscard]] const MoeWeights& layer_moe(int32_t l) const {
        return layers_[static_cast<size_t>(l)].ffn;
    }

    /// 多流数量（诊断用）
    [[nodiscard]] size_t multi_stream_count() const noexcept {
        return multi_streams_.size();
    }
    /// 第 i 个流（诊断用，可能为空）
    [[nodiscard]] const ExpertStream* multi_stream(size_t i) const noexcept {
        if (i >= multi_streams_.size()) return nullptr;
        return multi_streams_[i].get();
    }

    /// 热区刷新器（诊断用）
    [[nodiscard]] const ExpertResidentRefresher& resident_refresher()
        const noexcept {
        return refresh_;
    }

    /// 专家常驻池（诊断用）
    [[nodiscard]] const ExpertResidentPool& resident_pool() const noexcept {
        return resident_;
    }

    /// 专家热缓存（诊断用）
    [[nodiscard]] const ExpertCache& expert_cache() const noexcept {
        return expert_cache_;
    }

    /// 专家流（诊断用）
    [[nodiscard]] const ExpertStream& expert_stream() const noexcept {
        return expert_stream_;
    }

    /// GPU 权重存储（诊断用）
    [[nodiscard]] const GpuWeightStore& gpu_store() const noexcept {
        return gpu_store_;
    }

    /// 统计：累计前向耗时（秒）
    [[nodiscard]] double elapsed_seconds() const noexcept { return elapsed_; }
    [[nodiscard]] int64_t forwards() const noexcept { return forwards_; }

    /// 某层的 compress_ratio（来自 config 的 compress_ratios）
    [[nodiscard]] static int32_t ratios_of(int32_t layer);

private:
    ModelParams p_;
    std::vector<BlockWeights> layers_;
    std::vector<LayerRole> roles_;
    std::vector<LayerKvCache> caches_;

    // 顶层
    QuantWeight embed_;
    QuantWeight head_;
    std::vector<float> output_norm_;

    // 工作区
    std::vector<float> stream_;      // [hc_mult, dim]
    std::vector<float> pre_mix_;     // [hc_mult]
    std::vector<float> pre_mix_next_;
    std::vector<float> collapsed_;   // [dim]
    std::vector<float> normed_;      // [dim]

    /// 每层独立的参数与工作区。
    ///
    /// 不能共用一份：各层 compress_ratio 不同（0/2/1），
    /// 压缩状态（index_k_table、compressor 组内暂存）必须按层隔离，
    /// 否则层间会互相覆盖。
    /// GPU 权重常驻（未启用 GPU 时为空壳）
    GpuWeightStore gpu_store_;

    /// 六层调度（enable_tiering 为 false 时保持未初始化）
    ShardedMoE sharded_;

    /// 专家热缓存 + 投机预取（enable_expert_cache 为 false 时保持未初始化）
    ExpertCache expert_cache_;

    /// 专家常驻池（expert_resident_bytes 为 0 时保持未初始化）
    ExpertResidentPool resident_;

    /// 教师强制的 token 序列（DSV41_FORCE_TOKENS=<文件>）。
    /// 非空时逐步用它代替采样结果，把 KV cache 钉在参照轨迹上。
    std::vector<int32_t> force_tokens_;

    /// 专家流 / 常驻池绑定的设备号（-1 = 未决定）。
    /// 两张卡之间没有 P2P，池和 ExpertStream 必须在同一张卡上。
    int32_t expert_device_ = -1;

    /// 常驻池的配置先算好、暂存，等 ExpertStream 在目标卡上分配完
    /// 自己的缓冲之后再真正建池。
    ///
    /// 顺序为什么必须这样：池会按「该卡剩余显存」吃满，
    /// 如果先建池，ExpertStream::init 就 cudaMalloc 失败，
    /// 之后 use_stream 仍为 true 去用未初始化的流 -> 0xC0000005。
    ResidentConfig pending_pool_rc_;
    bool pending_pool_ = false;

    /// 每张卡一个专家常驻池（用户方案：两卡剩余显存都装专家）。
    ///
    /// 索引与 gpu_devices 对齐。
    /// 卡 i 的池只管落在卡 i 上的专家，互不干扰。
    /// 元素为空表示该卡没开池。
    std::vector<std::unique_ptr<ExpertResidentPool>> resident_pools_;

    /// 专家访问频次（用于按热度填满剩余显存）
    ExpertHeat heat_;
    /// 热区动态刷新（每 N 个 token 按热度重排热区）
    ExpertResidentRefresher refresh_;

    /// 每张卡的实测 H2D 带宽
    std::vector<int64_t> device_bandwidth_;

    /// 常驻权重（路由层/共享专家/注意力）该放哪张卡。
    /// = 带宽最低的那张。单卡时就是它自己。
    int32_t resident_device_ = -1;

    /// index_k_table 的静态映射：读层 → owner 层。
    ///
    /// 官方 SGLang 的 source_layer_of 是同一件事。
    /// own_k 层（2/8/14/20）值是自己；读层（24/28/32/36）值是 20；其余 -1。
    std::vector<int32_t> index_source_of_;

    /// 流式专家（_exps）该放哪张卡。
    /// = 带宽最高的那张。
    int32_t stream_device_ = -1;
    /// 路由专家的 GPU 流式执行（可选，单卡）
    ExpertStream expert_stream_;

    /// 多卡：每张卡一个流式执行器（B 方案）
    ///
    /// expert_split_across_gpus 为 true 时启用，此时优先于 expert_stream_。
    /// 目的有两个：
    ///   1. 加载阶段每张卡都要上传权重，避免一张卡装完就闲置
    ///      -> 防止驱动按 idle 把空闲的卡降到 300 MHz
    ///   2. 推理时不同专家在不同卡上并行
    std::vector<std::unique_ptr<ExpertStream>> multi_streams_;
    bool use_expert_stream_ = false;
    /// GPU 初始化失败时的告警（不影响推理，权重走 CPU）
    std::string gpu_init_warning_;

    std::vector<BlockParams> block_params_;
    std::vector<BlockWorkspace> block_workspaces_;

    /// 批量 prefill 的 attention 工作区（DSV41_ATTN_BATCH=1 时才用）。
    ///
    /// 跨层复用以避免每层重新分配 n×32768 的 q/o 缓冲；
    /// 逐 token 路径完全不碰它。
    AttnBatchWorkspace attn_batch_ws_;

    // ---- Engram ----
    //
    // 表在 part5（103 GiB），缺失时 engram_cache_ 不可用，
    // 注入被静默跳过：仍能出 token，只是少了 n-gram 记忆。
    EngramHasher hasher_;
    EngramCache engram_cache_;
    EngramParams engram_params_;
    std::vector<EngramWeights> engram_weights_;   // 按层
    EngramWorkspace engram_ws_;
    /// 已见 token 的压缩 id（长度 max_seq_len）
    std::vector<int32_t> token_ids_;

    std::vector<float> row_buf_;

    double elapsed_ = 0.0;
    int64_t forwards_ = 0;
};

}  // namespace dsv41
