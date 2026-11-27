// ============================================================================
// engram_meta.hpp —— engram 的哈希元数据（GSQ-RCO 版新增）
//
// UD-IQ1_S 版把这些参数放在 GGUF 的 KV 元数据里；
// GSQ-RCO 版把它们做成了独立张量：
//
//   engram_token_map.weight      (129280,)   I32
//     token id -> 压缩词表 id。范围 0..99091（压缩词表 99092 项）。
//     一个 token 可以映射到同一个压缩 id（多个 token 共享 n-gram 行）。
//
//   engram_primes.weight         (24, 2)     I64
//     24 个素数，从 16,000,057 起。每个 hash 桶一个乘数。
//
//   engram_offsets.weight        (24, 2)     I64
//     2 张表 x 24 个桶，每桶在表里的起始行号。
//     表 0 从 0 开始，表 1 从 384,006,168 开始（实测）。
//
//   engram_multipliers.weight    (4, 2)      I64
//     n-gram 位置乘数（8 个大整数，2 列 x 4 行）。
//
// 本模块只做「读出来 + 校验」，不做哈希计算本身
// （那部分在 engram_hash.cpp，两条路径共用同一套参数）。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

struct EngramMeta {
    /// token id -> 压缩词表 id
    std::vector<int32_t> token_map;

    /// 24 个 hash 乘数
    std::vector<int64_t> primes;

    /// 2 x 24 个桶起始行号
    std::vector<int64_t> offsets;

    /// n-gram 位置乘数
    std::vector<int64_t> multipliers;

    /// 推导出来的属性
    int32_t n_buckets = 0;       // primes.size()
    int32_t n_tables = 0;        // offsets.size() / max(1, n_buckets)
    int32_t compressed_vocab = 0; // token_map 的最大值 + 1

    [[nodiscard]] bool valid() const noexcept {
        return !token_map.empty() && !primes.empty() && !offsets.empty() &&
               !multipliers.empty();
    }
};

/// 从 loader 读四个元数据张量。
///
/// 四个都缺席时返回 false 且不报错（老版本 GGUF 没有这些张量，
/// 参数在 KV 元数据里，由 EngramHasher 自己解析）。
/// 部分缺席视为错误（说明文件不完整）。
bool load_engram_meta(const GgufLoader& loader, EngramMeta* out,
                      std::string* error = nullptr);

/// 描述
std::string describe_engram_meta(const EngramMeta& m);

}  // namespace dsv41
