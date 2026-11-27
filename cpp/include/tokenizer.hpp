// ============================================================================
// tokenizer.hpp —— BPE tokenizer，从 GGUF 元数据构建
//
// V4.1 Flash 用的是 GPT-2 风格的 byte-level BPE：
//   tokenizer.ggml.model = "gpt2"
//   tokenizer.ggml.tokens = [129280 个 token 字符串]
//   tokenizer.ggml.merges = [若干 "a b" 形式的合并对]
//   tokenizer.ggml.pre    = "joyai-llm"（预分词规则名）
//
// 本实现只做「预分词 + BPE 合并」两步，不做 chat template
// （那属于应用层，元数据里有完整模板，调用方可自行渲染）。
//
// 重难点在预分词：GPT-2 系的正则大致是
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// 这里用简化但等价的手写分类器，避免依赖 <regex>（性能差且行为不一致）。
// ============================================================================
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

class Tokenizer {
public:
    Tokenizer() = default;

    /// 从已加载的 GGUF 构建。
    ///
    /// 需要元数据里有 tokenizer.ggml.tokens 与 merges。
    /// 缺失时返回 false，error 说明原因。
    bool build(const GgufLoader& loader, std::string* error = nullptr);

    /// 编码文本为 token id 序列。
    /// 不自动加 BOS（V4.1 的 add_bos_token = false），
    /// 需要时调用方自行在首部插入 bos_id()。
    [[nodiscard]] std::vector<int32_t> encode(const std::string& text) const;

    /// 解码 token id 序列为文本。
    [[nodiscard]] std::string decode(const std::vector<int32_t>& ids) const;

    [[nodiscard]] int32_t vocab_size() const noexcept {
        return static_cast<int32_t>(id_to_token_.size());
    }
    [[nodiscard]] int32_t bos_id() const noexcept { return bos_id_; }
    [[nodiscard]] int32_t eos_id() const noexcept { return eos_id_; }
    [[nodiscard]] bool ready() const noexcept { return !id_to_token_.empty(); }

    /// 查 token 字符串对应的 id，找不到返回 -1
    [[nodiscard]] int32_t token_id(const std::string& tok) const;

    /// 该 token 是否为特殊 token（元数据 token_type 为 3 等）
    [[nodiscard]] bool is_special(int32_t id) const;

private:
    /// 对一段文本做预分词，返回若干子串
    [[nodiscard]] std::vector<std::string>
    pre_tokenize(const std::string& text) const;

    /// 对单个预分词片段做 BPE 合并，产出 token id
    void bpe_merge(const std::string& piece, std::vector<int32_t>* out) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;

    // 合并对：把 "a b" 编号成一个 id，值越小优先级越高
    std::unordered_map<std::string, int32_t> merge_rank_;

    std::vector<uint8_t> special_;   // 1 表示特殊 token
    int32_t bos_id_ = 0;
    int32_t eos_id_ = 1;
};

/// GPT-2 的 byte -> unicode 映射表（256 项，每项 1~3 字节 UTF-8）。
/// 下标是原始字节，值是映射后的字符串。
/// 用于把任意字节映射到可打印 Unicode，使 BPE 在字符串层面工作而不破坏二进制。
const std::array<std::string, 256>& gpt2_byte_to_unicode();

/// 反向映射：unicode 字符串 -> 原始字节
const std::unordered_map<std::string, uint8_t>& gpt2_unicode_to_byte();

}  // namespace dsv41
