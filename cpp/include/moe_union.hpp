// ============================================================================
// moe_union.hpp —— 批量 MoE 的「专家并集」调度
//
// 背景（用户的设计）：
//   prefill 一批 n 个 token 时，每个 token 各选 6 个专家，但不同 token 的
//   选择会重叠。**派任务机制不变** —— 仍然是动态认领一个个「任务」，
//   只不过任务的内容从「一个专家（对一个 token）」变成
//   「一个专家 + 所有用到它的 (token, 路由权重)」。
//
//   于是每个专家的 3 块权重在一次任务里只为一批 token 读一遍，
//   而不是每个 token 各读一遍。权重流量降为 (并集大小 / n×k)。
//
//   再叠上 gemv_q5k_batched（一个权重块对 T 个 token 各乘一次），
//   单个专家的计算也能并行摊薄。
//
// 这个文件只做「调度表」的构造，不碰 GPU，纯 CPU、可单测。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

/// 一个专家的任务：谁用到它、各自的路由权重
struct UnionTask {
    int32_t expert = -1;
    /// 两两对应：(token 在批内的下标, 该 token 给这个专家的路由权重)
    std::vector<int32_t> tokens;
    std::vector<float> weights;

    [[nodiscard]] int32_t n_tokens() const noexcept {
        return static_cast<int32_t>(tokens.size());
    }
};

/// 一批 token 的并集调度表
struct UnionPlan {
    std::vector<UnionTask> tasks;   // 按 expert 升序，便于顺序访存

    /// 去重后的专家数 = 要跑的任务数
    [[nodiscard]] int32_t n_tasks() const noexcept {
        return static_cast<int32_t>(tasks.size());
    }
    /// 原始「每 token 选 k 个」的总次数（不去重）
    [[nodiscard]] int32_t n_picks() const noexcept {
        int32_t s = 0;
        for (const auto& t : tasks) s += t.n_tokens();
        return s;
    }
};

/// 构造并集调度表。
///
///   picks         长度 n_tok * k，第 t 个 token 的选择在 [t*k, t*k+k)
///   weights       同上，对应的路由权重
///   n_tok, k      批大小、每 token 选几个专家
///   n_experts     专家总数（用于范围检查）
///
/// 约定：跳过越界 / 负数的选择（并计一次 dropped）；同一次选择重复不合并。
/// 结果按 expert 升序排序，tasks 内 tokens 按 token 下标升序。
UnionPlan build_union_plan(const int32_t* picks, const float* weights,
                           int32_t n_tok, int32_t k, int32_t n_experts,
                           int32_t* dropped);

/// 理论权重流量比：并集方案 / 逐 token 方案。
/// 1/k 表示完美合并（所有 token 选同一批专家），1.0 表示毫无重叠。
[[nodiscard]] double union_traffic_ratio(const UnionPlan& plan, int32_t n_tok);

}  // namespace dsv41
