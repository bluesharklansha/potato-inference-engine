// ============================================================================
// sampling.hpp —— 采样
//
// V4.1 官方推荐：temperature = 1.0，top_p = 1.0。
// 也就是说官方期望你**基本不采样**（temp=1 + top_p=1 等价于纯按分布抽样）。
//
// 本实现刻意保守：不确定的行为不加，避免和官方不一致。
// ============================================================================
#pragma once

#include <cstdint>

namespace dsv41 {

struct SampleConfig {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;        // 0 = 不限制
    float repetition_penalty = 1.0f;   // 1.0 = 不惩罚
};

/// xorshift64* 随机数发生器。
///
/// 不用 std 的分布器：它们在不同 STL 实现间结果不同，
/// 会让复现变得不可能。自带的算法是确定的。
class Rng {
public:
    explicit Rng(uint64_t seed = 0x9E3779B97F4A7C15ull) : s_(seed ? seed : 1) {}

    uint64_t next_u64() {
        uint64_t x = s_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s_ = x;
        return x * 0x2545F4914F6CDD1Dull;
    }

    /// [0, 1) 均匀分布
    float next_float() {
        return static_cast<float>(next_u64() >> 40) *
               (1.0f / 16777216.0f);
    }

private:
    uint64_t s_;
};

/// 采样一个 token。
///
/// logits:      长度 n_vocab
/// recent_ids:  最近生成的 token（用于 repetition penalty），可为空
/// n_recent:    recent_ids 的长度
///
/// 返回 token id。所有 logits 都是 -inf 时返回 0。
int32_t sample(const float* logits, int32_t n_vocab, const SampleConfig& cfg,
               Rng& rng, const int32_t* recent_ids = nullptr,
               int32_t n_recent = 0);

/// 贪心取最大。用于确定性测试。
int32_t argmax(const float* logits, int32_t n_vocab);

}  // namespace dsv41
