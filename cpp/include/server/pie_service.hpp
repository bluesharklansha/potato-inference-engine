#pragma once

// 把引擎包成「对话服务」：加载模型、拼 prompt、逐 token 解码、流式回调。
//
// 与 tests/ 里的一次性调用不同，这里是**长驻服务**：
//   * 模型只加载一次
//   * 每个请求复位 KV（Transformer 内部按 pos 覆写，不需要显式清）
//   * 引擎是单例，用互斥量串行化（本机单人使用，不做 batching）

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "sampling.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

namespace dsv41 {
namespace server {

struct ChatMessage {
    std::string role;     // system / user / assistant
    std::string content;
};

struct ChatOptions {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int32_t top_k = 0;
    float repetition_penalty = 1.1f;
    int32_t max_tokens = 256;
    std::vector<std::string> stop;
    uint64_t seed = 0;   // 0 = 用时间派生
};

struct ChatResult {
    bool ok = false;
    std::string error;
    /// 生成的完整文本（非流式请求直接用；流式请求也填，便于统计）
    std::string text;
    std::string finish_reason = "stop";   // stop / length
    int32_t n_prompt = 0;
    int32_t n_generated = 0;
    double seconds = 0.0;
};

/// 逐 token 回调：返回 false 表示调用方要求中止（客户端断开）
using PieceFn = std::function<bool(const std::string& piece)>;

class PieService {
public:
    /// 加载模型
    bool load(const std::vector<std::string>& shards, int32_t max_seq,
              std::string* error);

    [[nodiscard]] bool ready() const noexcept { return model_.ready(); }
    [[nodiscard]] int32_t vocab_size() const noexcept {
        return model_.params().vocab_size;
    }
    [[nodiscard]] int32_t max_seq() const noexcept {
        return model_.params().max_seq_len;
    }
    [[nodiscard]] int64_t forwards() const noexcept { return model_.forwards(); }
    [[nodiscard]] double elapsed_seconds() const noexcept {
        return model_.elapsed_seconds();
    }
    [[nodiscard]] const std::string& model_id() const noexcept { return model_id_; }

    /// 把对话消息拼成 prompt 文本（模板可换，见 docs/SERVER.md）
    [[nodiscard]] std::string build_prompt(
        const std::vector<ChatMessage>& messages) const;

    /// 生成。on_piece 可为空（此时只统计，不输出）。
    ChatResult chat(const std::vector<ChatMessage>& messages,
                    const ChatOptions& opt, const PieceFn& on_piece);

    /// 直接按 token 生成（/v1/completions 用）
    ChatResult complete(const std::string& prompt, const ChatOptions& opt,
                        const PieceFn& on_piece);

private:
    ChatResult run_tokens(const std::vector<int32_t>& prompt_ids,
                          const ChatOptions& opt, const PieceFn& on_piece);

    GgufLoader loader_;
    Tokenizer tok_;
    Transformer model_;
    std::mutex mu_;
    std::string model_id_ = "pie";
    std::string chat_template_ =
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n"
        "{% endfor %}assistant: ";
    std::vector<float> logits_;
    std::vector<int32_t> prompt_ids_;
};

/// 去掉尾部不完整的 UTF-8 序列，避免流式输出把汉字切成两半
size_t utf8_stable_len(const std::string& s);

}  // namespace server
}  // namespace dsv41
