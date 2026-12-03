// ============================================================================
// mhc.hpp —— Hyper-Connections（mHC）
//
// V4.1 的残差流不是一条，而是 hc_mult=4 条并行副本。
// 每个 Block 里 Attention 和 FFN 各自夹在 hc_pre / hc_post 之间。
//
// 参考实现：官方 inference/model.py 的 Block 类 +
//           inference/kernel.py 的 hc_split_sinkhorn_kernel
//
// 三个系数（pre / post / comb）由一次投影得出：
//
//   mixes = Linear(flatten(x, hc*dim)) * rsqrt(mean(x^2) + norm_eps)
//   其中 mixes 形状 [batch*seq, (2+hc)*hc] = [*, 24]
//
// 切分与激活（顺序很重要，见 kernel.py:413-478）：
//
//   pre[j]  = sigmoid(mixes[j]        * scale[0] + base[j])       + eps
//   post[j] = 2 * sigmoid(mixes[j+hc] * scale[1] + base[j+hc])
//   comb[j][k] = mixes[j*hc + k + 2*hc] * scale[2] + base[...]
//
//   comb 随后做：
//     1. 按行 softmax
//     2. + eps
//     3. 按列归一化（除以列和 + eps）
//     4. 再做 (sinkhorn_iters - 1) 轮「行归一 → 列归一」
//
// 最后的 comb 是**双随机矩阵**（行和≈列和≈1），
// 但注意因为每步都加了 eps，不是严格的双随机。
//
// 时序陷阱（源码注释明确）：
//   The coefficients a sublayer computes are used by the *next* one.
//   即 attention 算出的 pre 给 FFN 用，FFN 算出的 pre 返回给下一层。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

namespace dsv41 {

/// mHC 的超参数，全部来自 config.json
struct MhcConfig {
    int32_t hc_mult = 4;          // hc_mult
    int32_t sinkhorn_iters = 20;  // hc_sinkhorn_iters
    float   eps = 1e-6f;          // hc_eps
    float   norm_eps = 1e-20f;    // norm_eps，用于 rsqrt

    [[nodiscard]] int32_t mix_size() const noexcept {
        return (2 + hc_mult) * hc_mult;
    }
};

/// 一个 token 的三组系数
struct MhcCoeffs {
    std::vector<float> pre;   // 长度 hc_mult
    std::vector<float> post;  // 长度 hc_mult
    std::vector<float> comb;  // 长度 hc_mult * hc_mult，行主序 [j][k]
};

/// 把 mixes（长度 (2+hc)*hc）切成 pre/post/comb，并对 comb 做 Sinkhorn。
///
/// mixes:   投影输出，长度 = (2+hc)*hc
/// hc_scale: 长度 3
/// hc_base:  长度 (2+hc)*hc
///
/// 严格按 kernel.py 的运算顺序实现——Sinkhorn 对浮点顺序敏感，
/// 顺序错了结果会在小数点后几位偏离。
void split_sinkhorn(const float* mixes, const float* hc_scale,
                    const float* hc_base, const MhcConfig& cfg,
                    MhcCoeffs* out);

/// 计算 mixes。
///
/// x:         [hc_mult, dim] 的平铺流（先 hc 再 dim），共 hc_mult*dim 个
/// hc_fn:     (hc_mult*dim, mix_size) 的投影矩阵，行主序。
///            ★ 实测 GGUF 的 hc_attn_fn 形状是 (20480, 24)，即 (in, out)。
///            元素 (in=i, out=o) 在 hc_fn[i + o*(hc_mult*dim)]。
/// 返回长度 mix_size 的 mixes。
///
/// 先对整条 hc*dim 流算一个 rsqrt(mean(x^2)+norm_eps)（**每 token 一个统计量**），
/// 再左乘 hc_fn。
void compute_mixes(const float* x, int32_t hc_mult, int32_t dim,
                   const float* hc_fn, float norm_eps,
                   float* out_mixes);

/// 折叠：把 hc_mult 条副本加权合成一条。
///
/// x:       [hc_mult, dim]
/// pre:     长度 hc_mult
/// out:     长度 dim
/// 官方是 `sum(pre[j] * x[j])`，在 float32 里累加。
void hc_pre(const float* x, int32_t hc_mult, int32_t dim,
            const float* pre, float* out);

/// 展开：把子层输出变回 hc_mult 条副本，并混入残差。
///
/// x:        [dim]          子层输出
/// residual: [hc_mult, dim] 残差流
/// post:     长度 hc_mult
/// comb:     [hc_mult, hc_mult] 行主序
/// out:      [hc_mult, dim]
///
/// 官方公式：
///   y[j] = post[j] * x + Σ_k comb[j][k] * residual[k]
void hc_post(const float* x, const float* residual, int32_t hc_mult,
             int32_t dim, const float* post, const float* comb, float* out);

}  // namespace dsv41
