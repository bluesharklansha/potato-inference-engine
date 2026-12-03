// ============================================================================
//
//
//   forward(x, start_pos, pre_mix, main_x):
//     stage 0      : main_proj(3*dim -> dim) + main_norm
//     stage n-1    : norm + markov_head + confidence_head
//
//   forward_embed(main_hidden, input_ids):
//     draft_input_ids = [input_ids, noise x (block_size-1)]
//
//   forward_head(x, pre_mix, input_ids):
//     logits = head(norm(hc_pre(x, pre_mix)))
//     for i in 0..block_size-1:
//         logits_bias, markov_embed = markov_head(out_ids[i])
//         logits[i] += logits_bias
//         out_ids[i+1] = sample(logits[i])
//     confidence = confidence_head(x, markov_embeds)
//
//
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dsv41 {

class SafetensorsFile;
struct StTensor;

struct DsparkConfig {
    int32_t block_size = 5;
    int32_t noise_token_id = 128799;
    int32_t n_layers = 3;
    int32_t n_routed_experts = 128;
    int32_t n_activated_experts = 3;
    int32_t markov_rank = 256;
    std::vector<int32_t> target_layer_ids{37, 38, 39};
};

struct DsparkLayerRef {
    const StTensor* attn_sink = nullptr;
    const StTensor* q_norm = nullptr;
    const StTensor* kv_norm = nullptr;
    const StTensor* wq_a = nullptr;
    const StTensor* wq_a_scale = nullptr;
    const StTensor* wq_b = nullptr;
    const StTensor* wq_b_scale = nullptr;
    const StTensor* wkv = nullptr;
    const StTensor* wkv_scale = nullptr;
    const StTensor* wo_a = nullptr;
    const StTensor* wo_a_scale = nullptr;
    const StTensor* wo_b = nullptr;
    const StTensor* wo_b_scale = nullptr;

    // norm
    const StTensor* attn_norm = nullptr;
    const StTensor* ffn_norm = nullptr;

    // MoE
    const StTensor* gate = nullptr;          // [128, 5120] BF16
    const StTensor* gate_bias = nullptr;
    const StTensor* gate_bias_vl = nullptr;
    const StTensor* shared_w1 = nullptr;
    const StTensor* shared_w1_scale = nullptr;
    const StTensor* shared_w2 = nullptr;
    const StTensor* shared_w2_scale = nullptr;
    const StTensor* shared_w3 = nullptr;
    const StTensor* shared_w3_scale = nullptr;

    struct ExpertRef {
        const StTensor* w1 = nullptr;
        const StTensor* w1_scale = nullptr;
        const StTensor* w2 = nullptr;
        const StTensor* w2_scale = nullptr;
        const StTensor* w3 = nullptr;
        const StTensor* w3_scale = nullptr;
    };
    std::vector<ExpertRef> experts;

    const StTensor* hc_attn_base = nullptr;
    const StTensor* hc_attn_fn = nullptr;
    const StTensor* hc_attn_scale = nullptr;
    const StTensor* hc_ffn_base = nullptr;
    const StTensor* hc_ffn_fn = nullptr;
    const StTensor* hc_ffn_scale = nullptr;

    const StTensor* main_proj = nullptr;
    const StTensor* main_proj_scale = nullptr;
    const StTensor* main_norm = nullptr;

    const StTensor* norm = nullptr;
    const StTensor* markov_embed = nullptr;    // [129280, 256] BF16
    const StTensor* markov_head = nullptr;     // [129280, 256] BF16
    const StTensor* confidence_proj = nullptr; // [1, 5376] BF16
};

class DsparkWeights {
public:
    DsparkWeights() = default;
    ~DsparkWeights();   // defined in .cpp (Impl is incomplete here)
    DsparkWeights(const DsparkWeights&) = delete;
    DsparkWeights& operator=(const DsparkWeights&) = delete;

    bool open(const std::vector<std::string>& paths, const DsparkConfig& cfg,
              std::string* error = nullptr);

    void close();
    [[nodiscard]] bool ready() const noexcept { return ready_; }

    [[nodiscard]] const DsparkConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const std::vector<DsparkLayerRef>& layers() const noexcept {
        return layers_;
    }

    [[nodiscard]] const uint8_t* ptr(const StTensor* t) const;

    [[nodiscard]] bool present() const noexcept { return !layers_.empty(); }

    [[nodiscard]] std::string describe() const;

private:
    struct Impl;
    // 裸指针而不是 unique_ptr：Impl 在头文件里是不完整类型，
    // unique_ptr 的默认删除器会在实例化出 DsparkWeights 析构时
    // 要求完整类型，导致编译失败。析构在 .cpp 里 delete。
    Impl* impl_ = nullptr;
    DsparkConfig cfg_;
    std::vector<DsparkLayerRef> layers_;
    bool ready_ = false;
};

}  // namespace dsv41
