// ============================================================================
// dsv41_config.hpp —— DeepSeek-V4.1-Flash-1017 的硬编码架构常量
//
// 本引擎只服务这一个模型。数值全部来自
//   deepseek-ai/DeepSeek-V4.1-Flash-1017  config.json 的 text_config
// 改模型必须改这里，不做运行时自动探测——专用实现才有意义。
// ============================================================================
#pragma once

#include <cstdint>
#include <array>
#include <string_view>

namespace dsv41 {

inline constexpr std::string_view kModelId = "deepseek-ai/DeepSeek-V4.1-Flash-1017";

struct ModelConfig {
    // ---- 基础尺寸 ----
    int32_t vocab_size            = 129280;
    int32_t hidden_size           = 5120;
    int32_t moe_intermediate_size = 2304;
    int32_t num_hidden_layers     = 40;

    // ---- 注意力（MLA）----
    int32_t num_attention_heads   = 64;
    int32_t num_key_value_heads   = 1;
    int32_t head_dim              = 512;
    int32_t qk_rope_head_dim      = 64;
    int32_t q_lora_rank           = 1280;
    int32_t o_lora_rank           = 1024;
    int32_t o_groups              = 8;

    // ---- MoE：384 路由 + 1 共享，每 token 选 6 ----
    int32_t n_routed_experts      = 384;
    int32_t n_shared_experts      = 1;
    int32_t num_experts_per_tok   = 6;

    // ---- 稀疏注意力 ----
    int32_t sliding_window        = 128;
    int32_t index_topk            = 512;

    // ---- engram（n-gram 查表，非矩阵乘）----
    std::array<int64_t, 2> engram_num_embeddings{384006168, 384016682};
    int32_t engram_n_heads        = 8;
    int32_t engram_head_dim       = 256;
    int32_t engram_max_ngram_size = 4;

    // ---- dspark（3 层 MTP 草稿头）----
    int32_t num_nextn_predict_layers = 3;

    int64_t max_position_embeddings = 1048576;

    // ------------------------------------------------------------------
    // 派生量
    // ------------------------------------------------------------------

    [[nodiscard]] constexpr int64_t total_expert_slots() const noexcept {
        return static_cast<int64_t>(num_hidden_layers) * n_routed_experts;
    }

    /// 每 token 的 FFN 计算次数：6 路由 + 1 共享
    ///
    /// 注意：共享专家是**独立 2D 张量**（ffn_*_shexp，Q5_K）且**GPU 静态常驻**，
    /// 每 token 搬 0 字节。所以这个 7 不能用来算搬运量 —— 那是
    /// streamed_experts_per_token()（=6）的事。混用会让字节数虚高 16.7%。
    [[nodiscard]] constexpr int32_t active_experts_per_token() const noexcept {
        return num_experts_per_tok + n_shared_experts;
    }

    /// 每 token 真正需要**从低层搬运**的专家数（只有路由专家）
    [[nodiscard]] constexpr int32_t streamed_experts_per_token() const noexcept {
        return num_experts_per_tok;
    }

    /// 单专家参数量。SwiGLU: gate + up + down 各 h x moe_inter
    [[nodiscard]] constexpr int64_t params_per_expert() const noexcept {
        return 3LL * hidden_size * moe_intermediate_size;
    }

    [[nodiscard]] constexpr int64_t routed_params() const noexcept {
        return params_per_expert() * n_routed_experts * num_hidden_layers;
    }

    [[nodiscard]] constexpr int64_t active_routed_params() const noexcept {
        return params_per_expert() * num_experts_per_tok * num_hidden_layers;
    }

    /// 激活比。V4.1 Flash 约 1.56%——分层设计成立的前提。
    [[nodiscard]] constexpr double activation_ratio() const noexcept {
        return static_cast<double>(active_routed_params()) /
               static_cast<double>(routed_params());
    }

    /// 每 token 最坏情况下需从低层拉取的字节数（全部激活专家都不在缓存）。
    [[nodiscard]] constexpr int64_t per_token_stream_bytes(
        double bits_per_weight) const noexcept {
        const int64_t per = static_cast<int64_t>(
            static_cast<double>(params_per_expert()) * bits_per_weight / 8.0);
        // 用 streamed（=6）而不是 active（=7）：共享专家常驻，不搬
        return per * streamed_experts_per_token();
    }
};

inline constexpr ModelConfig kCfg{};

// ============================================================================
// 量化格式：只要 Bonsai 三值与常规 IQ/Q 两类
// ============================================================================

enum class QuantKind : uint8_t { Ternary, US, IQ };

struct QuantFormat {
    std::string_view name;
    double bits_per_weight;   // 含 scale 的真实平均位宽
    QuantKind kind;
    bool needs_rotation;      // Bonsai 的 Hadamard 旋转已折叠进权重

    [[nodiscard]] constexpr int64_t expert_bytes(const ModelConfig& c) const noexcept {
        return static_cast<int64_t>(
            static_cast<double>(c.params_per_expert()) * bits_per_weight / 8.0);
    }
};

// Bonsai 三值：{-1,0,+1}，每 128 权重一个 FP16 scale
inline constexpr QuantFormat kBonsaiPTQ10{
    "Bonsai-PTQ1_0", 1.75, QuantKind::Ternary, true};
inline constexpr QuantFormat kBonsaiPQ20{
    "Bonsai-PQ2_0", 2.13, QuantKind::Ternary, true};

// 常规 IQ/Q 系列
inline constexpr QuantFormat kUDIQ1S{"UD-IQ1_S", 1.75, QuantKind::US, false};
inline constexpr QuantFormat kUDIQ1M{"UD-IQ1_M", 1.94, QuantKind::US, false};
// UD-IQ3_XXS 的专家层实测为 down@MXFP4 + gate/up@IQ2_XS|IQ2_XXS 混合。
// 名义 bpw 取加权平均（用于粗略估算）；精确的逐层布局由 expert_layout 给出。
inline constexpr QuantFormat kUDIQ3XXS{"UD-IQ3_XXS", 3.106, QuantKind::US, false};
inline constexpr QuantFormat kUDQ2KXL{"UD-Q2_K_XL", 2.56, QuantKind::US, false};
inline constexpr QuantFormat kQ2K{"Q2_K", 2.96, QuantKind::US, false};
inline constexpr QuantFormat kFP4Native{"FP4-native", 4.0, QuantKind::US, false};

}  // namespace dsv41
