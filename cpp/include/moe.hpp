// ============================================================================
// moe.hpp —— MoE 路由
//
// V4.1 Flash 的路由参数（来自 config.json）：
//   scoring_func      = "sqrtsoftplus"
//   topk_method       = "noaux_tc"
//   n_routed_experts  = 384
//   num_experts_per_tok = 6
//   n_shared_experts  = 1
//   norm_topk_prob    = true
//   routed_scaling_factor = 1.5
//
// 两个都不是标准做法，必须按定义实现：
//
// sqrtsoftplus:  score = sqrt(softplus(logit))
//                softplus(x) = log(1 + exp(x))
//                sqrt 是为了压窄动态范围，让路由更平滑
//
// noaux_tc:      "NoAux" 指**不用辅助损失**做负载均衡，
//                改用「可学习偏置项」加在 gate 上参与 top-k 选择，
//                但偏置**不参与**权重计算。这是 DeepSeek V3 起的做法。
//                实际流程：
//                  s = sqrtsoftplus(logit)
//                  s' = s + bias          （仅用于选 top-k）
//                  top-k by s'
//                  权重 = s[选中] / sum(s[选中])  （用 s，不用 s'）
//                  再乘 routed_scaling_factor
//
// norm_topk_prob = true 就是上面的归一化步骤。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

/// 一个 token 的路由结果
struct RouteResult {
    // 选中的专家编号，长度 = n_used
    std::vector<int32_t> experts;
    // 对应的权重，长度 = n_used，已归一化并乘以 scaling_factor
    std::vector<float> weights;
};

/// sqrtsoftplus 打分。
///
/// softplus 直接用 log1p(exp(x)) 会在 x 大时溢出，
/// 用 log1p(exp(-|x|)) + max(x,0) 的稳定形式。
float sqrtsoftplus(float x);

/// 路由超参数。
///
/// 全部对应官方 inference/model.py 的 Gate 类。
struct RouteConfig {
    int32_t n_used = 6;
    float route_scale = 1.5f;     // routed_scaling_factor
    bool  norm_topk = true;       // norm_topk_prob
    /// gate_temp：官方代码里 scores 先除以它再做激活。
    /// config.json 没有这个字段，官方 ModelArgs 里的默认值需从权重确认；
    /// 按 1.0 处理（即不缩放）是安全的下界。
    float gate_temp = 1.0f;
};

/// 路由一个 token。
///
/// gate_logits: 长度 n_experts，是 gate 层的原始输出（**未除 gate_temp、未激活**）
/// bias:        长度 n_experts，noaux_tc 的可学习偏置；可为 nullptr
///
/// 官方实现（model.py Gate.forward）：
///   scores = linear(x, w) / gate_temp
///   scores = softplus(scores).sqrt()
///   indices = (scores + bias).topk(k)      ← 偏置只影响选择
///   weights = scores[indices]              ← 权重用未加偏置的 score
///   weights /= sum + 1e-20                 ← 注意是 1e-20，不是 norm_eps
///   weights *= route_scale
RouteResult route_token(const float* gate_logits, int32_t n_experts,
                        const float* bias, const RouteConfig& cfg);

/// 便利重载：全用默认超参
RouteResult route_token(const float* gate_logits, int32_t n_experts,
                        const float* bias, int32_t n_used, float scaling,
                        bool norm_topk, float gate_temp = 1.0f);

/// 共享专家是否参与路由。
///
/// V4.1 的 n_shared_experts = 1，共享专家**不经过路由**，
/// 每个 token 都必然执行它。所以调用方要：
///   路由结果 = route_token(...) 的 n_used 个
///   + 固定执行 1 个共享专家
constexpr int32_t kSharedExperts = 1;

}  // namespace dsv41
