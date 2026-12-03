// ============================================================================
// gguf_loader.hpp —— GGUF 分片加载与张量定位
//
// 只服务于 DeepSeek-V4.1-Flash-1017 的 UD-IQ1_S / UD-IQ3_XXS 打包，
// 不做通用 GGUF 支持。
//
// 分片规则（实测，2026-10-24）：
//   part1: 纯元数据，96 个 KV，0 个 tensor，5,780,923 B
//   part2+: 每个分片自带 GGUF 头 + split.no / split.count
//           part2 split.no=1, part3=2, part4=3, part5=4
//
// 关键：**张量目录分散在各分片里**，不是集中在 part1。
// 所以加载器必须遍历全部分片，把 (name -> 所在分片, 分片内偏移) 建成索引。
//
// 内存策略：mmap 只读映射，不拷贝。
//   217 GiB 的模型如果读进内存，本机 48 GiB 内存立刻 OOM。
//   mmap 让操作系统按需调页，这也是分层存储的地基——
//   上层要做的是「控制哪些页常驻」，而不是「自己搬字节」。
// ============================================================================
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

/// GGML 张量类型（只列本引擎实际遇到的）
enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    MXFP4 = 39,
    /// Q1_0 与 Q2_0 是较新加入 ggml 的两种低比特类型。
    /// Q2_0 的块大小是 **64**（不是 256），详见 dequant.hpp。
    Q2_0 = 42,
};

/// 张量在虚拟地址空间中的位置。
///
/// 多个分片各自 mmap，所以需要记录属于哪一块映射。
struct TensorRef {
    std::string name;
    std::vector<int64_t> shape;
    GgmlType type = GgmlType::F32;

    int32_t split_index = -1;   // 所在分片（0-based）
    int64_t offset_in_split = 0;  // 分片内的绝对文件偏移
    int64_t n_bytes = 0;

    [[nodiscard]] int64_t n_elements() const;
    [[nodiscard]] bool valid() const noexcept { return split_index >= 0; }
};

/// 分片描述
struct ShardInfo {
    std::string path;
    int64_t size = 0;
    int32_t split_no = -1;     // GGUF metadata split.no
    int32_t split_count = -1;
};

/// 加载结果
struct LoadStats {
    int32_t n_shards = 0;
    int32_t n_tensors = 0;
    int64_t total_tensor_bytes = 0;
    // 按类型统计的字节数，用于核对量化分布
    std::unordered_map<uint32_t, int64_t> bytes_by_type;
    // 缺失的分片索引
    std::vector<int32_t> missing_shards;
};

/// GGUF 多分片只读加载器。
///
/// 只做两件事：
///   1. 解析每个分片的头，建立张量名索引
///   2. mmap 全部文件，保证加载后不再有 IO（页面由 OS 管理）
///
/// 不做：反量化、计算、专家放置。那些是上层的事。
class GgufLoader {
public:
    GgufLoader();
    ~GgufLoader();

    GgufLoader(const GgufLoader&) = delete;
    GgufLoader& operator=(const GgufLoader&) = delete;

    /// 打开一个分片集合。
    ///
    /// shard_paths 必须按 part1..partN 顺序给出。
    /// 允许缺席（用于只下了一部分分片的场景），缺失会记在 stats 里。
    /// 返回 false 表示连第一个分片都读不了。
    bool open(const std::vector<std::string>& shard_paths,
              std::string* error = nullptr);

    /// 张量查表。未找到返回无效 TensorRef。
    [[nodiscard]] const TensorRef* find(const std::string& name) const;

    /// 枚举全部张量（用于统计、格式分析）。
    ///
    /// 返回顺序与 GGUF 文件里的声明顺序一致，跨分片按 split_index 递增。
    /// 只读访问，不复制。
    [[nodiscard]] const std::vector<TensorRef>& all_tensors() const;

    /// 张量数据的只读指针（已 mmap，无需释放）。
    /// 若张量所在分片未加载，返回 nullptr。
    [[nodiscard]] const uint8_t* data(const TensorRef& t) const;

    /// 把所有张量的 mmap 页读进系统文件缓存（RAM），返回读到的字节数。
    ///
    /// 为什么需要：mmap 只建虚拟映射，首次访问每页触发一次缺页中断从磁盘读。
    /// 实测单专家 IQ1_S 冷访问 14.45 ms/专家，页热后 1.55 ms。
    /// 若显存装不下（2118 个专家需 13.63 GiB，常驻权重又占 5.6 GiB），
    /// 未命中会频繁缺页。
    ///
    /// 预热后未命中成本从 4.00 ms 降到 3.02 ms（6.59 MiB / 2.13 GB/s），省 25%。
    ///
    /// 代价：把 217 GiB 读一遍，顺序读 900 MB/s 约 4 分钟。
    /// RAM 274 GB 装得下，但 Windows 的 standby list 可回收，
    /// 所以预热后应避免再分配大块内存。
    ///
    /// on_progress(bytes_done, bytes_total, shard_index) 可为空。
    ///
    /// max_bytes > 0 时**预热到该字节数就停**，剩下的页留在磁盘上（L5）。
    ///
    /// 为什么要这个上限（用户的分层模型 L1~L6）：
    ///   L1 满了去 L2，L2 满了去 L3（留预留空间），L3 满了或没有去 L4，
    ///   L4 满了或没有去 L5。所以预热不是"全读进来"，而是"能装多少装多少"，
    ///   装到系统只剩 2 GB 就必须停 —— 这台机器没开页面文件，吃到底会出事。
    int64_t warm_up_all(
        const std::function<void(int64_t, int64_t, int32_t)>& on_progress =
            nullptr,
        int64_t max_bytes = -1) const;

    [[nodiscard]] const LoadStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const std::vector<ShardInfo>& shards() const noexcept {
        return shards_;
    }

    /// 元数据（标量：整数与字符串）
    [[nodiscard]] bool has_meta(const std::string& key) const;
    [[nodiscard]] int64_t meta_int(const std::string& key,
                                   int64_t def = 0) const;
    [[nodiscard]] std::string meta_str(const std::string& key) const;

    // ---- 数组元数据 ----
    //
    // tokenizer 需要 tokens / merges 两个大字符串数组，
    // 加载器必须把它们保留下来，不能像普通标量那样跳过。

    /// 该 key 是否为字符串数组
    [[nodiscard]] bool has_str_array(const std::string& key) const;

    /// 取字符串数组的引用。不存在时返回空 vector。
    [[nodiscard]] const std::vector<std::string>&
    meta_str_array(const std::string& key) const;

    /// 该 key 是否为整数数组
    [[nodiscard]] bool has_int_array(const std::string& key) const;

    /// 取整数数组的引用。不存在时返回空 vector。
    [[nodiscard]] const std::vector<int64_t>&
    meta_int_array(const std::string& key) const;

    /// 打印索引摘要
    [[nodiscard]] std::string describe() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<ShardInfo> shards_;
    LoadStats stats_;
};

/// 按名字估算张量字节数（按 GGML 块结构精确计算）。
/// 未知类型返回 -1。
int64_t ggml_tensor_bytes(GgmlType t, const std::vector<int64_t>& shape);

/// 类型的每块元素数与字节数。未知返回 false。
bool ggml_block_info(GgmlType t, int64_t* block_elems, int64_t* block_bytes);

/// 类型名
const char* ggml_type_name(GgmlType t);

}  // namespace dsv41
