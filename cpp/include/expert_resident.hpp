// ============================================================================
// expert_resident.hpp —— 常驻显存的专家池（预取与热缓存的执行端）
//
// 这是「闲时预取」真正落地的地方。用户的要求写得很明确：
//
//   1. **确定性读取永远优先**
//      本 token 必需搬的专家，优先级最高。
//      预取只在 PCIe 空闲（确定性读完之后）才动。
//
//   2. **预取窗口有明确起止**
//      开始：token t 的第 N 层确定性读取完成
//      结束：token t+1 的第 N 层路由结果出来
//      路由一出来，预测就没价值了 —— 直接按真值保留/丢弃，
//      只把「真需要但还没取」的补上。
//
//   3. **预取错误立即止损**
//      路由结果与预测不符时，丢弃预测错的专家（让位给真需要的），
//      不为了「用完已经搬的」而强行使用错误专家。
//
// 与 ExpertStream 的区别：
//   ExpertStream 用一块 16 MB 的 ping-pong 缓冲，搬了就覆盖 —— 无法常驻。
//   本模块持有一块真实的常驻显存池，按槽位管理，
//   专家进去后可以跨 token 保留（除非被驱逐）。
//
// 槽位设计：
//   固定大小槽位（单专家最大字节），避免碎片。
//   每槽一个显存块 + 一个 host 侧的元数据（层/专家/最近使用）。
//
// 预取执行模型（关键）：
//   不用独立的 io stream 竞争，而是**主动让路**：
//   - 每次确定性请求先检查预取是否在进行，是则同步等待它让出
//   - 预取每次只搬一个专家（细粒度），搬完立刻检查是否有确定性请求
//   这样确定性请求最多等一个专家的搬运时间（~2 ms），不会饿死。
// ============================================================================
#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

class ExpertHeat;

/// 槽位状态
enum class SlotState : uint8_t {
    Empty = 0,     // 空闲
    Loading = 1,   // 正在搬（确定性）
    Prefetching = 2, // 正在搬（预取，可被打断）
    Resident = 3,  // 已就位
};

/// 一个槽位
struct ResidentSlot {
    void*    device_ptr = nullptr;   // 显存块
    int32_t  device = -1;
    int64_t  bytes = 0;              // 容量
    SlotState state = SlotState::Empty;

    int32_t  layer = -1;
    int32_t  expert = -1;
    int32_t  tag = 0;          // 0=gate, 1=up, 2=down
    void*    ev = nullptr;     // 该槽最后一次装载的事件（预取要用）
    int32_t  zone = 0;         // 0=热, 1=计算, 2=预取（分区模式下有效）
    uint64_t last_used = 0;
};

struct ResidentStats {
    int64_t deterministic_loads = 0;
    int64_t deterministic_hits = 0;
    int64_t prefetch_started = 0;
    int64_t prefetch_completed = 0;
    int64_t prefetch_hits = 0;        // 预取的专家后来真用上了
    int64_t prefetch_wasted = 0;      // 预取错了
    int64_t prefetch_aborted = 0;
    /// 因热区装载率不足而跳过预取的次数（阈值机制生效）
    int64_t prefetch_skipped_low_fill = 0;
    /// warm_from_heat 里装入失败的专家数
    int64_t warm_failed = 0;
    /// 其中 fetch 回调失败（拿不到 mmap 指针）
    int64_t warm_fetch_fail = 0;
    /// 其中 load_into_zone 失败（槽位/传输）
    int64_t warm_load_fail = 0;     // 被确定性请求打断
    int64_t evictions = 0;
    int64_t bytes_loaded = 0;
    int64_t bytes_prefetched = 0;

    [[nodiscard]] double prefetch_accuracy() const noexcept {
        const int64_t t = prefetch_completed;
        return t ? static_cast<double>(prefetch_hits) / static_cast<double>(t)
                 : 0.0;
    }
};

struct ResidentConfig {
    int32_t  device = 0;
    int64_t  slot_bytes = 0;      // 单槽容量（>= 单专家最大字节）
    int32_t  n_slots = 0;         // 槽位数（= 容量 / slot_bytes）
    /// 预取开关
    bool     enable_prefetch = true;

    /// 预取门槛：热区装载率达到这个比例才允许预取。
    ///
    /// 用户原话「热专家全放进去才预取，或者设定一个预取的阈值」。
    ///
    /// 为什么需要：热区可能因显存不足只装了一部分，
    /// 此时下个 token 的专家连热区都没覆盖全，
    /// 预取的命中率必然低，白占 PCIe 带宽。
    ///
    /// 0.9 表示热区装到 90% 才开始预取。
    /// <= 0 表示不设门槛（旧行为）。
    double   hot_fill_threshold = 0.9;

    /// ---- 三区划分（用户方案）----
    ///
    /// 0 表示不分区（旧的全局 LRU 行为）。
    /// 三者之和不得超过 n_slots；不足部分归入热区。
    ///
    /// 为什么要分区：
    ///   全局 LRU 下，当前 token 的计算专家会把刚装入的热专家挤掉，
    ///   导致热专家命中率归零。必须给热区「不可驱逐」的保证。
    int32_t  compute_slots = 0;    // m：当前需要的专家，用完释放
    int32_t  prefetch_slots = 0;   // m：预取下一轮的专家

    /// 热区槽位数（= n_slots - compute_slots - prefetch_slots）
    [[nodiscard]] int32_t hot_slots() const noexcept {
        const int32_t r = n_slots - compute_slots - prefetch_slots;
        return r > 0 ? r : 0;
    }
    [[nodiscard]] bool partitioned() const noexcept {
        return compute_slots > 0 || prefetch_slots > 0;
    }
};

/// 常驻专家池
///
/// 线程模型：推理主循环单线程。prefetch 相关的时间检查是纯查询，
/// 不加锁；这里保留 mutex 是为了将来真的做后台线程时不用改接口。
class ExpertResidentPool {
public:
    ExpertResidentPool() = default;
    ~ExpertResidentPool();

    ExpertResidentPool(const ExpertResidentPool&) = delete;
    ExpertResidentPool& operator=(const ExpertResidentPool&) = delete;

    bool init(const ResidentConfig& cfg, std::string* error = nullptr);
    void shutdown();
    [[nodiscard]] bool ready() const noexcept { return !slots_.empty(); }

    /// 确定性请求：确保 (layer,expert) 在显存里，返回其显存指针。
    ///
    /// 这是**最高优先级**：会等待正在进行的预取让路。
    /// 命中直接返回；未命中则找一个空槽（或驱逐 LRU 后）搬进来。
    ///
    /// src 是该专家在 mmap 里的地址，bytes 是其字节数。
    /// tag: 0=gate, 1=up, 2=down（一个专家有 3 个张量，各自独立成槽）
    /// 投机预取：把一个专家的某一块权重异步装进池（池自己的流）。
    /// 只用真正空闲的槽（绝不驱逐），线程安全，拷完 record 事件；
    /// 消费者命中时让消费流等该事件（预取流与消费流不同，无隐式顺序）。
    void prefetch_async(int32_t layer, int32_t expert, int32_t tag,
                        const void* src, int64_t bytes);

    /// 同步预取流
    void prefetch_sync();

    const void* ensure_resident(int32_t layer, int32_t expert, int32_t tag,
                                const void* src, int64_t bytes,
                                std::string* error = nullptr,
                                void* ld_stream = nullptr);

    /// 兼容旧签名（tag 默认 0）
    const void* ensure_resident(int32_t layer, int32_t expert,
                                const void* src, int64_t bytes,
                                std::string* error = nullptr,
                                void* ld_stream = nullptr) {
        return ensure_resident(layer, expert, 0, src, bytes, error, ld_stream);
    }

    /// 按热度预热：把最热的专家装进来。
    ///
    /// heat: 访问频次表
    /// fetch: 回调 (layer, expert, tag) -> (src 指针, 字节数)，
    ///        返回 false 表示该专家取不到（跳过）
    ///
    /// 只在 heat.warmed_up() 后调用才有意义。
    /// 返回实际装入的专家数（不含 tag，一个专家算 1）。
    int32_t warm_from_heat(
        const ExpertHeat& heat,
        const std::function<bool(int32_t layer, int32_t expert, int32_t tag,
                                 const void** src, int64_t* bytes)>& fetch,
        int32_t max_experts);

    /// 释放计算区（一个 token 算完后调用）。
    /// 把 [h, h+compute_slots) 里所有已进驻的专家卸掉。
    /// 返回释放的槽位数。
    int32_t release_compute_zone();

    /// 各区的使用情况（诊断用）。
    [[nodiscard]] std::string describe_zones() const;

    /// 查询是否已常驻（不触发加载）。
    [[nodiscard]] const void* peek(int32_t layer, int32_t expert,
                                   int32_t tag = 0) const;

    /// 列出当前所有已驻留的 (layer, expert) 对。
    /// 供热区刷新器判断哪些该换出去。
    [[nodiscard]] std::vector<std::pair<int32_t, int32_t>> resident_list()
        const;

    /// 强制把一个专家踢出热区（释放它的 3 个槽）。
    void evict(int32_t layer, int32_t expert);

    /// 总槽位数（诊断 / 刷新器配置用）
    [[nodiscard]] int32_t total_slots() const noexcept {
        return cfg_.n_slots;
    }

    /// 加载用的流（空则用 matvec_stream()）。
    ///
    /// 为什么要能换流：池 miss 时的 H2D 如果和计算在同一流上，就永远串行
    /// —— 流水线起不来。调用方把它设成一条**独立的拷贝流**，再把下一位
    /// 专家的 ensure_resident 提前调用，H2D 就能和当前专家的计算重叠。
    void set_load_stream(void* s) noexcept { load_stream_ = s; }
    [[nodiscard]] void* load_stream() const noexcept { return load_stream_; }
    /// 本池绑定的 CUDA 设备号（-1 = 未初始化）。
    [[nodiscard]] int32_t device() const noexcept { return cfg_.device; }


    /// 热区槽位数
    [[nodiscard]] int32_t hot_zone_slots() const noexcept {
        return cfg_.hot_slots();
    }

    // ---- 预取 ----

    /// 开始为下一个 token 预取。
    ///
    /// 调用时机：本 token 的确定性读取全部完成后。
    /// 之后每次 step_prefetch() 搬一个专家。
    void begin_prefetch();

    /// 搬一个专家进来（预取）。
    ///
    /// 返回 true 表示搬了一个；false 表示没东西可搬/槽位已满/预取已结束。
    /// 每次调用前会检查 should_yield()，有确定性请求就让路。
    bool step_prefetch(int32_t layer, int32_t expert, int32_t tag,
                       const void* src, int64_t bytes,
                       std::string* error = nullptr);

    /// 结束预取（路由结果出来后调用）。
    ///
    /// 此时已知真实路由，按真值做三件事：
    ///   1. 保留命中的预取专家（计入 prefetch_hits）
    ///   2. 丢弃预测错的（计入 prefetch_wasted，释放槽位）
    ///   3. 返回「真需要但还没常驻」的专家列表，调用方立刻补取
    ///
    /// routed: 本层真实的专家集合
    void finish_prefetch(int32_t layer, const std::vector<int32_t>& routed,
                         std::vector<int32_t>* still_needed);

    /// 是否有确定性请求在等待（预取应让路）
    void set_yield_flag(bool on) { yield_requested_ = on; }
    [[nodiscard]] bool should_yield() const noexcept {
        return yield_requested_;
    }

    [[nodiscard]] const ResidentStats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::string describe() const;

private:
    struct Key {
        int32_t layer;
        int32_t expert;
        int32_t tag;   // 0=gate, 1=up, 2=down
        bool operator==(const Key& o) const noexcept {
            return layer == o.layer && expert == o.expert && tag == o.tag;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return ((static_cast<size_t>(k.layer) << 20) ^
                    static_cast<size_t>(k.expert)) *
                       4 +
                   static_cast<size_t>(k.tag);
        }
    };

    int32_t find_free_slot();
    int32_t find_free_slot_in_zone(int32_t zone);
    /// 直接装进指定区（热区填充用）
    const void* load_into_zone(int32_t zone, int32_t layer, int32_t expert,
                               int32_t tag, const void* src, int64_t bytes,
                               std::string* error);
    int32_t find_victim_in_zone(int32_t zone);
    int32_t find_victim();          // 优先挑「预取错了」的，其次 LRU
    void    mark_used(int32_t slot);
    void    release_slot(int32_t slot);

    ResidentConfig cfg_;
    ResidentStats stats_;

    /// 见 set_load_stream()
    void* load_stream_ = nullptr;

    std::vector<ResidentSlot> slots_;

    /// 整块显存基址。
    ///
    /// 为什么不用逐槽 cudaMalloc：496 次 4 MiB 的独立分配把显存切成
    /// 496 个碎片，之后 ExpertStream 要一小块反而分配不出来
    /// （实测显存还剩 3 GiB 却 cudaMalloc 失败，专家全部回退 CPU，
    ///   耗时从 1.6 秒涨到 43 秒且不报任何错）。
    /// 改成一次大分配 + 自己切片：零碎片，分配次数 496 -> 1。
    void*   pool_base_ptr_ = nullptr;
    int64_t pool_total_bytes_ = 0;
    std::mutex mu_;                    // 保护 index_/slots_（预取与确定性请求并发）
    void* prefetch_stream_ = nullptr;  // 池自己的预取流
    std::unordered_map<Key, int32_t, KeyHash> index_;   // key -> slot
    std::list<int32_t> lru_;   // 槽位索引，front = 最久未用

    uint64_t tick_ = 0;
    bool yield_requested_ = false;
    bool prefetching_ = false;

    // ---- pinned 暂存环（把 pageable mmap 的 H2D 变成真正的异步）----
    //
    // src 是 GGUF mmap（pageable）。对 pageable 源 cudaMemcpyAsync 实际是
    // 同步的（驱动要先 stage 到内部缓冲）。实测 prefill n=200：
    //   forward_multi_x 里 load 占 92%（26721 ms / 31.5 GB ≈ 1.2 GB/s）
    //   而 PCIe 探测 card0 是 9.8 GB/s。
    // 先用 host memcpy 拷到 pinned 暂存，再异步 H2D；4 槽轮转 + event
    // 保证暂存不被下一次拷贝覆盖。
    static const int32_t kStageN = 4;
    void* stage_buf_[kStageN] = {};
    void* stage_ev_[kStageN] = {};
    int32_t stage_next_ = 0;
    bool stage_failed_ = false;

    /// 预取阶段已搬入的 (layer -> 专家列表)，用于 finish_prefetch 判定命中
    std::unordered_map<int32_t, std::vector<int32_t>> prefetched_;
    /// 预取阶段对应的 token 序号（用于区分跨 token）
    uint64_t prefetch_epoch_ = 0;
};

}  // namespace dsv41
