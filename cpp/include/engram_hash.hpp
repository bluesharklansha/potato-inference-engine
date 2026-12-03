// ============================================================================
// engram_hash.hpp —— Engram 的 n-gram 哈希查表
//
// 官方实现：inference/engram.py 的 NgramHashState.forward
//
// 与 engram.hpp 的区别：
//   engram.hpp   只管「行缓存 + IQ4_NL 反量化」，把 engram 当成一张普通表
//   本文件       负责「token 序列 → 行号」，即哈希算法本身
//
// 关键：GGUF 已经把哈希参数存下来了，不需要重算：
//   deepseek41.engram.token_map          压缩词表映射（129280 项）
//   deepseek41.engram.compressed_vocab_size  99092
//   deepseek41.ple.layer_multipliers     每层 8 个乘数（8 = heads_per_ngram）
//   deepseek41.ple.head_offsets          每层每头的桶起始偏移
//   deepseek41.ple.head_vocab_sizes      每层每头的桶大小（即质数模数）
//   deepseek41.ple.ngram_size            4
//
// 官方代码里 multipliers 是用 np.random.default_rng(10007*layer_id) 生成的，
// primes 是用 sympy.isprime 搜出来的——**在 C++ 里复现这两者既没必要也容易错**。
// GGUF 直接给了结果，用文件里的值。
//
// 哈希算法（engram.py:230-240）：
//   tokens = [t[pos], t[pos-1], t[pos-2], t[pos-3]]   （越界或 DEAD 填 pad_id）
//   rolling = tokens[0] * mult[0]
//   for i in 1..3:
//       rolling = rolling XOR (tokens[i] * mult[i])
//       hashes.append(rolling % primes[i-1])        ← 注意索引是 i-1
//   return hashes + offsets                          ← 每 (ngram_size, head) 独立桶区
//
// 所以一个位置产出 (ngram_size - 1) × n_heads = 3 × 8 = 24 个行号。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

/// 一个 engram 层的哈希布局
struct EngramLayerHash {
    int32_t layer_id = -1;
    int32_t ngram_size = 4;
    int32_t n_heads = 8;

    /// 每层 ngram_size 个乘数（GGUF 的 layer_multipliers 按层拼接）
    std::vector<int64_t> multipliers;

    /// 桶偏移与大小：[ngram_size-1][n_heads]
    /// head_offsets / head_vocab_sizes 在 GGUF 里是扁平数组
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_sizes;

    /// 一个位置产出的行号个数 = (ngram_size-1) * n_heads
    [[nodiscard]] int32_t n_hash_cols() const noexcept {
        return (ngram_size - 1) * n_heads;
    }
};

/// Engram 哈希器
class EngramHasher {
public:
    EngramHasher() = default;

    /// 从 GGUF 元数据构建。
    ///
    /// 需要以下 key 全部存在：
    ///   deepseek41.engram.token_map
    ///   deepseek41.engram.pad_token_id
    ///   deepseek41.ple.layers
    ///   deepseek41.ple.ngram_size
    ///   deepseek41.ple.heads_per_ngram
    ///   deepseek41.ple.layer_multipliers
    ///   deepseek41.ple.head_offsets
    ///   deepseek41.ple.head_vocab_sizes
    bool build(const GgufLoader& loader, std::string* error = nullptr);

    /// GSQ-RCO 版的后备构建路径：参数不在 KV 元数据里，而在
    /// engram_token_map / engram_primes / engram_offsets /
    /// engram_multipliers 四个独立张量里。
    bool build_from_tensors(const GgufLoader& loader,
                            std::string* error = nullptr);

    [[nodiscard]] bool ready() const noexcept { return !layers_.empty(); }

    /// 该层是否参与 engram（只有 ple.layers 里的层）
    [[nodiscard]] bool has_layer(int32_t layer_id) const;

    [[nodiscard]] int32_t ngram_size() const noexcept { return ngram_size_; }
    [[nodiscard]] int32_t n_heads() const noexcept { return n_heads_; }
    [[nodiscard]] int32_t n_hash_cols() const noexcept {
        return (ngram_size_ - 1) * n_heads_;
    }

    /// 计算一个位置的行号。
    ///
    /// quantized_tokens: 已经过 token_map 映射的 token id 序列（整个已见前缀）
    /// pos:              当前位置
    /// layer_id:         层号
    /// out:              长度 n_hash_cols()，值是**该层表内**的行号
    ///
    /// 越界或 DEAD 的 look-back 用 pad_id 填充。
    void hash_at(const int32_t* quantized_tokens, int32_t pos, int32_t layer_id,
                 int64_t* out) const;

    /// token_map 映射。token_map 长度 = 原词表大小。
    [[nodiscard]] int32_t map_token(int32_t token_id) const {
        if (token_id < 0 ||
            token_id >= static_cast<int32_t>(token_map_.size()))
            return pad_id_;
        return token_map_[static_cast<size_t>(token_id)];
    }

    /// 已见 token 的压缩 id 缓存。
    ///
    /// 官方用 `self.cache` 维护；这里做成外部提供，
    /// 调用方需把每个位置映射后的 id 填进这个数组，供 look-back 使用。
    [[nodiscard]] int32_t pad_id() const noexcept { return pad_id_; }
    [[nodiscard]] int32_t dead_id() const noexcept { return kDead; }

    /// DEAD 标记：图像 span 内的 token 不参与任何 n-gram
    static constexpr int32_t kDead = -1;

    [[nodiscard]] std::string describe() const;

private:
    std::vector<int32_t> token_map_;
    int32_t pad_id_ = 2;
    int32_t ngram_size_ = 4;
    int32_t n_heads_ = 8;
    int32_t compressed_vocab_ = 0;

    /// 按 layer_id 索引；未参与的层 layer_id = -1
    std::vector<EngramLayerHash> layers_;
    std::vector<int32_t> layer_ids_;
};

}  // namespace dsv41
