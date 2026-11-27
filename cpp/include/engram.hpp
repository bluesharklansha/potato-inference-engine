// ============================================================================
// engram.hpp —— engram（PLE）查表层
//
// 这是整个引擎里**唯一不属于专家调度**的权重路径。
//
// 实测结构（解析真实 GGUF）：
//   tensor  per_layer_token_embd.weight
//   shape   (256, 768022850)   IQ4_NL
//   768022850 = 384,006,168 + 384,016,682
//               两段分别是 engram_num_embeddings 的两张表
//   单行    256 / 32 * 18 = 144 字节
//
// 为什么必须走独立路径：
//   1. 访问模式是按行随机查表，不是矩阵乘；
//      每个 token 命中几十行，行与行之间无空间局部性
//   2. 单行 144 B，PCIe 传一次的开销远超收益 => 不能放显存
//   3. 99,092（compressed_vocab）× 144 B ≈ 14 MB，
//      热区完全放得下内存
//
// 所以：内存放热行（LRU），盘放全量 103 GiB，网络不参与。
//
// 与专家调度的关系：完全独立。同一 token 里 engram 查表与专家搬运
// 可以并行，共用 PCIe 时需在调度器里分配带宽预算。
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

/// IQ4_NL 的单行大小：256 维 / 32 每块 * 18 字节
constexpr int32_t kEngramRowBytes = 144;
constexpr int32_t kEngramHeadDim = 256;

/// 一张 engram 表的描述
struct EngramTable {
    int32_t index = 0;          // 0 或 1
    int64_t n_rows = 0;
    int64_t start_row = 0;      // 在整个 tensor 里的起始行
    int64_t max_ngram = 4;      // 该表接受的 n-gram 阶数（由 ple 元数据决定）

    [[nodiscard]] int64_t bytes() const noexcept {
        return n_rows * kEngramRowBytes;
    }
};

/// 缓存统计
struct EngramCacheStats {
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t evictions = 0;
    int64_t bytes_loaded = 0;

    [[nodiscard]] double hit_rate() const noexcept {
        const int64_t t = hits + misses;
        return t ? static_cast<double>(hits) / static_cast<double>(t) : 0.0;
    }
};

/// engram 行缓存。
///
/// 设计：
///   - 行粒度 LRU，单行 144 B
///   - 缓存容量按字节给出，建议 64 MiB ~ 4 GiB
///   - 未命中时从 mmap 直接拷进缓存（mmap 本身有 OS 页缓存，
///     所以这里其实是「二次缓存」，但仍有价值：
///     OS 页缓存是 4K 粒度，而这个缓存是行粒度，命中率高得多）
///
/// 线程安全：**不是**线程安全的。调用方需保证单线程访问，
/// 或在外层加锁。理由是热路径上每 token 要查几十次，加锁开销明显。
class EngramCache {
public:
    EngramCache() = default;

    /// 绑定权重来源。
    /// data 指向 per_layer_token_embd 张量的起始地址（已 mmap）。
    /// capacity_bytes 是缓存上限，0 表示不限（全部装下）。
    bool attach(const uint8_t* data, int64_t total_rows, int64_t capacity_bytes,
                std::string* error = nullptr);

    /// 本机是否有可用的 engram 权重
    [[nodiscard]] bool ready() const noexcept { return data_ != nullptr; }

    /// 查一行，返回指向 144 字节的指针。
    ///
    /// 指针在下次调用可能失效（LRU 淘汰），调用方需立即使用或拷走。
    /// 返回 nullptr 表示越界或未 attach。
    [[nodiscard]] const uint8_t* row(int64_t index);

    /// 只查缓存不加载（用于统计）
    [[nodiscard]] bool peek(int64_t index) const;

    [[nodiscard]] const EngramCacheStats& stats() const noexcept { return stats_; }
    [[nodiscard]] double resident_ratio() const noexcept {
        return total_rows_ ? static_cast<double>(entries_.size()) /
                             static_cast<double>(total_rows_) : 0.0;
    }
    [[nodiscard]] int64_t resident_bytes() const noexcept {
        return static_cast<int64_t>(entries_.size()) * kEngramRowBytes;
    }

    /// 清空，用于测试
    void reset();

    [[nodiscard]] std::string describe() const;

private:
    void evict_if_needed();

    const uint8_t* data_ = nullptr;
    int64_t total_rows_ = 0;
    int64_t capacity_bytes_ = 0;

    // LRU：list 存 key，map 存 key -> (list 迭代器, 行数据偏移)
    // 行数据集中存在一个平铺 buffer 里，避免每行一次分配
    std::list<int64_t> lru_;
    struct Entry {
        std::list<int64_t>::iterator pos;
        int64_t slot = 0;   // 在 buffer_ 中的槽位
    };
    std::unordered_map<int64_t, Entry> entries_;

    std::vector<uint8_t> buffer_;   // slot * 144
    int64_t next_slot_ = 0;
    std::vector<int64_t> free_slots_;

    EngramCacheStats stats_;
};

/// 从 GGUF 元数据构建 engram 表描述。
///
/// 依据：
///   deepseek41.engram.vocab_size            = 16000000
///   deepseek41.engram.compressed_vocab_size = 99092
///   deepseek41.ple.ngram_size               = 4
///   deepseek41.ple.layers                   = [1, 14]
///
/// 注意：两张表的行数来自 config 的 engram_num_embeddings，
/// 在 GGUF 元数据里没有直接对应字段，只能从 tensor 总行数推断。
bool build_engram_tables(const GgufLoader& loader,
                         std::vector<EngramTable>* out,
                         std::string* error = nullptr);

// ---------------------------------------------------------------------------
// IQ4_NL 反量化（单行）
//
// IQ4_NL 也是 16 项查表格式，每块 32 个权重：
//   ggml_half d      2 B
//   uint8_t qs[16]  16 B  （每字节两个 4-bit 索引）
//   = 18 字节 / 32 权重
//
// 权重 = kvalues_iq4nl[索引] * d，其中 kvalues 是 16 个固定浮点值。
// ---------------------------------------------------------------------------
constexpr int kIQ4NLBlockElems = 32;
constexpr int kIQ4NLBlockBytes = 18;

/// 反量化一行 IQ4_NL 到 float 数组（长度至少 head_dim）。
void dequant_iq4nl_row(const uint8_t* src, float* dst, int32_t n);

}  // namespace dsv41
