// ============================================================================
// tier_model.hpp —— 六层存储 + L1 的四个整体
//
// 用户定义的第一层：**四个整体（unit）**
//   unit 0 = GPU0 显存
//   unit 1 = GPU1 显存
//   unit 2 = NUMA0（CPU 侧，含 CPU L1~L3 隐式缓存）
//   unit 3 = NUMA1（CPU 侧，含 CPU L1~L3 隐式缓存）
//
// 硬约束：**一个专家整体落在某一个 unit 内，绝不跨 unit 拆分。**
// 理由——把专家的 gate/up/down 拆到两个 NUMA 节点，每次专家计算都要付
// 跨节点延迟罚（实测可达同节点的 1.5~2 倍）。GPU 之间同理，跨卡访问要过 PCIe。
//
// 关于 CPU L1~L3：容量上是 MB 级（Xeon E5-2696v3 双路合计约 90 MB L3），
// 而单个专家在 UD-IQ1_S 下是 7.74 MB——整块 CPU 缓存只能装约 11 个专家。
// 且 L1/L2 由硬件管理，软件无法直接"放置"数据进去。
// 因此 NUMA unit 的**可分配容量按内存计**，CPU L1~L3 作为该通路的隐式缓存，
// 影响的是这条通路的有效带宽，不是容量。
// ============================================================================
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dsv41 {

constexpr int64_t kGiB = 1LL << 30;

enum class Tier : uint8_t {
    L1_Hot = 1,      // 显存 / CPU-NUMA 通路
    L2_Ram = 2,      // 系统内存（大块驻留，非 LRU 缓存）
    L3_Optane = 3,   // 傲腾作缓存，可设 0
    L4_SsdCache = 4, // 固态作缓存，可设 0
    L5_Gguf = 5,     // GGUF 存放处
    L6_Network = 6,  // HTTP/FTP/WebDAV range 按需拉取
};

enum class MediaKind : uint8_t {
    Vram,
    Dimm,        // 内存条
    Optane,
    Nvme,
    SataSsd,
    Hdd,
    Network,
    Disabled,
};

enum class SplitPolicy : uint8_t {
    Uniform,   // 按 unit 数均分
    Priority,  // 按 unit 实测带宽加权
};

/// L1 中的一个整体。专家整体落在其中，不拆分。
///
/// 四整体的语义（用户定义）：
///   GPU0 / GPU1  —— 显存
///   NUMA0 / NUMA1 —— CPU 及其 L1~L3 缓存
///
/// 关于 CPU 侧的重要说明：
///   NUMA 单元的**容量**按该节点可用的内存计（专家得先有地方放），
///   但它的**价值**不取决于内存带宽，而取决于 CPU L3 的容量。
///
///   原因：DDR3/DDR4 这类窄带内存（34~76 GB/s）跑专家流式会直接拖慢推理，
///   延迟和 NUMA 跨节点开销远比理论带宽更伤。真正能让 CPU「帮扶」起来的，
///   是大三缓平台（Xeon Max 的 HBM+L3、EPYC 3D V-Cache 的 786 MB L3 等）——
///   热专家命中 L3 时根本不走内存，这才是 CPU 值得承担工作的场景。
///
///   所以本结构体单独记录 l3_cache_bytes，并据此计算 effective_score。
///   开发机（双路 E5-2696v3，约 90 MB L3 合计）得分会很低，这是**正确**的，
///   不能因此把 CPU 路径做残——开源项目要在别人的大三缓机器上跑得好。
struct HotUnit {
    int32_t     id = 0;
    MediaKind   media = MediaKind::Vram;

    /// 可分配给专家权重的容量（字节）。
    /// GPU: 显存总量 - 保留量。
    /// NUMA: 该节点可用内存（专家驻地），CPU L1~L3 是通路缓存，不计入容量。
    int64_t capacity_bytes = 0;

    /// 向该 unit 搬运数据的实测有效带宽（字节/秒）。
    /// 启动时探测，不信任标称值——本机链路会因接触不良降级。
    int64_t bandwidth_bytes_per_sec = 0;

    /// 该 unit 对应的 NUMA 节点。GPU 也有归属节点。
    int32_t numa_node = 0;

    /// 已分配的专家槽位数（由 planner 填写）
    int32_t assigned_slots = 0;

    // ---- CPU 侧独有：缓存层级 ----
    // GPU 单元这些为 0。
    int64_t l1_cache_bytes = 0;   // 全部核心合计（含 L1d/L1i）
    int64_t l2_cache_bytes = 0;
    int64_t l3_cache_bytes = 0;   // 关键：决定能钉住多少热专家

    /// 是否为 GPU 单元。CPU 后端与 CUDA 后端据此分派。
    [[nodiscard]] bool is_gpu() const noexcept {
        return media == MediaKind::Vram;
    }

    /// 该单元能直接钉在 CPU 缓存里的专家槽位数（L3 为主，L2 计入少量）。
    /// 这只是**上界**：真实命中还取决于访问模式，不是放进去就一定命中。
    [[nodiscard]] int64_t cache_resident_slots(int64_t expert_bytes) const noexcept {
        if (expert_bytes <= 0) return 0;
        // L3 可被软件策略有效利用；L2 太小且被硬件频繁逐出，按 1/4 折算。
        const int64_t usable = l3_cache_bytes + l2_cache_bytes / 4;
        return usable / expert_bytes;
    }

    /// 用于 PRIORITY 加权的有效评分。
    ///
    /// 关键：**不能用 DRAM 标称带宽当基数**。
    /// 专家权重是随机访问的大块数据，内存实际只能跑到标称的 1/3 左右
    /// （延迟、预取失效、NUMA 跨节点罚叠加所致）。把 17 GB/s 的 DDR3
    /// 当 17 GB/s 用，会让规划严重高估 CPU 单元——这正是"DDR3 直接拖慢
    /// 推理"在数值上的来源。
    ///
    /// 正确的模型是加权和：
    ///   命中 L3 的部分 → 按缓存级速度（远高于内存）
    ///   未命中的部分   → 按内存**有效**带宽（标称 × 折算系数）
    ///
    /// 本机：L3 只能钉 11 个专家（占比 0.07%），几乎全部走内存有效带宽，
    /// 得分很低——这是正确的，符合"聊胜于无"。
    /// 大三缓机器：L3 能钉数百个专家，命中部分贡献显著，得分才真正抬起来。
    [[nodiscard]] double effective_score(int64_t expert_bytes,
                                         int64_t total_slots) const noexcept {
        if (bandwidth_bytes_per_sec <= 0) return 0.0;
        const double nominal = static_cast<double>(bandwidth_bytes_per_sec);
        if (is_gpu() || total_slots <= 0 || expert_bytes <= 0) return nominal;

        /// 内存随机访问的有效带宽折算。经验值，取偏保守的 0.35。
        constexpr double kDramEfficiency = 0.35;
        /// L3 相对内存的速度倍数。取 16x，不夸大。
        constexpr double kL3Speedup = 16.0;

        const double resident =
            static_cast<double>(cache_resident_slots(expert_bytes));
        const double hit = std::min(1.0, resident / static_cast<double>(total_slots));

        const double dram_eff = nominal * kDramEfficiency;
        return dram_eff * ((1.0 - hit) + kL3Speedup * hit);
    }
};

/// L3 / L4 可选缓存层。capacity=0 即关闭。
struct CacheTierSpec {
    Tier      tier = Tier::L3_Optane;
    MediaKind media = MediaKind::Disabled;
    std::string path;
    int64_t   capacity_bytes = 0;

    [[nodiscard]] bool enabled() const noexcept { return capacity_bytes > 0; }
};

/// 第 6 层：协议 range 按需拉取。
/// 用户明确这是 HTTP/FTP/WebDAV 的 HTTP Range，**不是**把网络盘映射成盘符。
struct NetworkSpec {
    bool        enabled = false;
    std::string protocol = "http";   // http | ftp | webdav
    std::string base_url;
    std::string user;
    std::string password;
    std::string cache_dir;           // 已下载字节的本地落点，可空
    int64_t     cache_capacity_bytes = 0;
    int32_t     max_connections = 4;
    int32_t     min_range_bytes = 4 << 20;
    bool        tls_verify = true;
};

/// 混合精度 KV 策略：按上下文位置比例分段，K/V 独立位宽。
struct KvSegment {
    double  upper_ratio;  // 该段覆盖到上下文的比例上界
    uint8_t k_bits;
    uint8_t v_bits;
};

struct HybridKvPolicy {
    std::string name;
    std::vector<KvSegment> segments;  // 按 upper_ratio 升序

    /// 给定位置占比，返回 (k_bits, v_bits)
    ///
    /// 空 segments 时返回 {16,16}（全精度）而不是崩溃——
    /// back() 对空 vector 是 UB，这是必须守住的边界。
    [[nodiscard]] std::pair<uint8_t, uint8_t> bits_for(double ratio) const {
        if (segments.empty()) return {uint8_t{16}, uint8_t{16}};
        for (const auto& s : segments) {
            if (ratio <= s.upper_ratio) return {s.k_bits, s.v_bits};
        }
        const auto& last = segments.back();
        return {last.k_bits, last.v_bits};
    }
};

struct StorageConfig {
    std::vector<HotUnit> units;
    SplitPolicy split_policy = SplitPolicy::Priority;

    /// 可用显存中分给专家权重的比例，其余留给 KV/激活/框架。
    double vram_weight_fraction = 0.92;

    // L2 系统内存中允许引擎使用的量
    int64_t ram_budget_bytes = 0;
    int32_t numa_nodes = 1;
    bool    pin_expert_to_numa = true;

    CacheTierSpec optane;
    CacheTierSpec ssd_cache;

    NetworkSpec network;
    HybridKvPolicy kv_policy;

    /// 返回配置问题列表，空表示自洽。只报告，不自动修复。
    [[nodiscard]] std::vector<std::string> validate() const;
};

/// 内置 KV 预设
std::vector<HybridKvPolicy> builtin_kv_presets();

}  // namespace dsv41
