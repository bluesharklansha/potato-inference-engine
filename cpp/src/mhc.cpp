// ============================================================================
// mhc.cpp
//
// 运算顺序严格对齐 official inference/kernel.py 的
// hc_split_sinkhorn_kernel（行 413-465）。Sinkhorn 是迭代归一化，
// 顺序或累加方式不同都会让结果在小数点后偏离。
// ============================================================================
#include "mhc.hpp"

#include <cmath>
#include <cstring>

#include "cpu_lane_pool.hpp"

namespace dsv41 {

namespace {

/// 官方用 T.sigmoid，即 1/(1+exp(-x))。
/// 对极大负数 exp(-x) 会溢出成 inf，1/inf=0，结果正确但会报警。
/// 用分段形式避免：
///   x >= 0 : 1/(1+e^-x)
///   x <  0 : e^x/(1+e^x)
float stable_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

}  // namespace

void compute_mixes(const float* x, int32_t hc_mult, int32_t dim,
                   const float* hc_fn, float norm_eps, float* out_mixes) {
    const int32_t stream = hc_mult * dim;
    const int32_t mix_size = (2 + hc_mult) * hc_mult;

    // ---- 1. 每 token 一个统计量：rsqrt(mean(x^2) + norm_eps) ----
    // model.py: rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
    // 注意是 mean 不是 sum，且 eps 用 norm_eps（1e-20）不是 hc_eps
    double ss = 0.0;
    for (int32_t i = 0; i < stream; ++i) {
        ss += static_cast<float>(x[i]) * x[i];
    }
    const double mean = ss / static_cast<float>(stream);
    const float rsqrt = static_cast<float>(1.0 / std::sqrt(mean + norm_eps));

    // ---- 2. mixes = F.linear(x, hc_fn) * rsqrt ----
    //
    // ★ 布局方向（实测 GGUF）：hc_attn_fn 形状是 (20480, 24)
    //   即 (hc*dim, mix_size) = (in, out)。
    //   torch 侧的权重是 [out, in] = [24, 20480]，GGUF 存的是它的转置，
    //   与「dims[0] 变化最快」的行主序约定一致。
    //
    //   元素 (in=i, out=o) 在 hc_fn[i + o * stream]。
    //   早期版本按 [mix_size, stream] 索引（row = hc_fn + r*stream），
    //   把 in/out 搞反了，会得到完全错误的 mixes。
    // 8 个输出列交错推进：每列自己的累加仍严格按 i 递增（与标量版逐位一致，
    // 因为没有 FMA 收缩、也没有重排），但 8 条独立依赖链把 add 延迟藏起来。
    // 现在进一步把 24 列按 8 列一块分给独立线程池 instance(2)（3 个任务）：
    // 单线程读 1.92MB/次 受单核带宽限制（实测引擎里 ~0.3ms/次），多线程
    // 同时读不同列可提高 DRAM 带宽利用率；每列的算术次序不变 -> 逐位一致。
    auto run_range = [&](int32_t o0, int32_t o1) {
        int32_t o = o0;
        for (; o + 8 <= o1; o += 8) {
            const float* c0 = hc_fn + static_cast<int64_t>(o + 0) * stream;
            const float* c1 = hc_fn + static_cast<int64_t>(o + 1) * stream;
            const float* c2 = hc_fn + static_cast<int64_t>(o + 2) * stream;
            const float* c3 = hc_fn + static_cast<int64_t>(o + 3) * stream;
            const float* c4 = hc_fn + static_cast<int64_t>(o + 4) * stream;
            const float* c5 = hc_fn + static_cast<int64_t>(o + 5) * stream;
            const float* c6 = hc_fn + static_cast<int64_t>(o + 6) * stream;
            const float* c7 = hc_fn + static_cast<int64_t>(o + 7) * stream;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t i = 0; i < stream; ++i) {
                const float xi = x[i];
                a0 += c0[i] * xi;
                a1 += c1[i] * xi;
                a2 += c2[i] * xi;
                a3 += c3[i] * xi;
                a4 += c4[i] * xi;
                a5 += c5[i] * xi;
                a6 += c6[i] * xi;
                a7 += c7[i] * xi;
            }
            out_mixes[o + 0] = static_cast<float>(a0) * rsqrt;
            out_mixes[o + 1] = static_cast<float>(a1) * rsqrt;
            out_mixes[o + 2] = static_cast<float>(a2) * rsqrt;
            out_mixes[o + 3] = static_cast<float>(a3) * rsqrt;
            out_mixes[o + 4] = static_cast<float>(a4) * rsqrt;
            out_mixes[o + 5] = static_cast<float>(a5) * rsqrt;
            out_mixes[o + 6] = static_cast<float>(a6) * rsqrt;
            out_mixes[o + 7] = static_cast<float>(a7) * rsqrt;
        }
        for (; o < o1; ++o) {
            const float* col = hc_fn + static_cast<int64_t>(o) * stream;
            float acc = 0.0f;
            for (int32_t i = 0; i < stream; ++i) {
                acc += static_cast<float>(col[i]) * x[i];
            }
            out_mixes[o] = static_cast<float>(acc) * rsqrt;
        }
    };
    const int32_t groups = (mix_size + 7) / 8;
    if (groups <= 1) {
        run_range(0, mix_size);
    } else {
        CpuLanePool::instance(2).run(groups, groups, [&](int32_t g) {
            const int32_t o0 = g * 8;
            const int32_t o1 = (o0 + 8 < mix_size) ? o0 + 8 : mix_size;
            run_range(o0, o1);
        });
    }
}

void split_sinkhorn(const float* mixes, const float* hc_scale,
                    const float* hc_base, const MhcConfig& cfg,
                    MhcCoeffs* out) {
    const int32_t hc = cfg.hc_mult;
    const float eps = cfg.eps;

    out->pre.assign(static_cast<size_t>(hc), 0.0f);
    out->post.assign(static_cast<size_t>(hc), 0.0f);
    out->comb.assign(static_cast<size_t>(hc) * hc, 0.0f);

    // ---- pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps ----
    for (int32_t j = 0; j < hc; ++j) {
        out->pre[static_cast<size_t>(j)] =
            stable_sigmoid(mixes[j] * hc_scale[0] + hc_base[j]) + eps;
    }

    // ---- post[j] = 2 * sigmoid(mixes[j+hc] * scale[1] + base[j+hc]) ----
    for (int32_t j = 0; j < hc; ++j) {
        out->post[static_cast<size_t>(j)] =
            2.0f * stable_sigmoid(mixes[j + hc] * hc_scale[1] +
                                  hc_base[j + hc]);
    }

    // ---- comb[j][k] = mixes[j*hc + k + 2*hc] * scale[2] + base[...] ----
    float* comb = out->comb.data();
    for (int32_t j = 0; j < hc; ++j) {
        for (int32_t k = 0; k < hc; ++k) {
            const int32_t idx = j * hc + k + 2 * hc;
            comb[static_cast<size_t>(j) * hc + static_cast<size_t>(k)] =
                mixes[idx] * hc_scale[2] + hc_base[idx];
        }
    }

    // ---- comb = softmax(comb, dim=-1) + eps ----
    // kernel.py: 先 reduce_max(dim=1) 再做 exp(x - max)，最后 reduce_sum(dim=1)
    for (int32_t j = 0; j < hc; ++j) {
        float* row = comb + static_cast<size_t>(j) * hc;
        float mx = row[0];
        for (int32_t k = 1; k < hc; ++k) mx = std::max(mx, row[k]);
        double sum = 0.0;
        for (int32_t k = 0; k < hc; ++k) {
            row[k] = std::exp(row[k] - mx);
            sum += row[k];
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (int32_t k = 0; k < hc; ++k) {
            row[k] = row[k] * inv + eps;
        }
    }

    // ---- comb = comb / (comb.sum(dim=0) + eps) ----
    // 按列归一化
    for (int32_t k = 0; k < hc; ++k) {
        double cs = 0.0;
        for (int32_t j = 0; j < hc; ++j) {
            cs += comb[static_cast<size_t>(j) * hc + static_cast<size_t>(k)];
        }
        const float d = static_cast<float>(cs) + eps;
        for (int32_t j = 0; j < hc; ++j) {
            comb[static_cast<size_t>(j) * hc + static_cast<size_t>(k)] /= d;
        }
    }

    // ---- (sinkhorn_iters - 1) 轮：行归一 → 列归一 ----
    // kernel.py 的循环次数是 sinkhorn_iters - 1，因为上面已经做过一次
    // 「行 softmax + 列归一」，等效于第一轮
    for (int32_t it = 0; it < cfg.sinkhorn_iters - 1; ++it) {
        // 行归一
        for (int32_t j = 0; j < hc; ++j) {
            float* row = comb + static_cast<size_t>(j) * hc;
            double rs = 0.0;
            for (int32_t k = 0; k < hc; ++k) rs += row[k];
            const float d = static_cast<float>(rs) + eps;
            for (int32_t k = 0; k < hc; ++k) row[k] /= d;
        }
        // 列归一
        for (int32_t k = 0; k < hc; ++k) {
            double cs = 0.0;
            for (int32_t j = 0; j < hc; ++j) {
                cs += comb[static_cast<size_t>(j) * hc + static_cast<size_t>(k)];
            }
            const float d = static_cast<float>(cs) + eps;
            for (int32_t j = 0; j < hc; ++j) {
                comb[static_cast<size_t>(j) * hc + static_cast<size_t>(k)] /= d;
            }
        }
    }
}

void hc_pre(const float* x, int32_t hc_mult, int32_t dim,
            const float* pre, float* out) {
    // model.py: y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
    // 即 out[d] = Σ_j pre[j] * x[j][d]
    for (int32_t d = 0; d < dim; ++d) out[d] = 0.0f;

    // 用 double 累加，与官方 .float() 的低精度路径不完全一致，
    // 但误差方向更小；若要对拍需改成 float 累加
    for (int32_t j = 0; j < hc_mult; ++j) {
        const float w = pre[j];
        const float* src = x + static_cast<int64_t>(j) * dim;
        for (int32_t d = 0; d < dim; ++d) out[d] += w * src[d];
    }
}

void hc_post(const float* x, const float* residual, int32_t hc_mult,
             int32_t dim, const float* post, const float* comb, float* out) {
    // 参考实现 model.py:967：
    //   y = post.unsqueeze(-1) * x.unsqueeze(-2)
    //       + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    //
    // 维度推导（保留 batch 维）：
    //   residual [b,s,hc,d] --unsqueeze(-2)--> [b,s,hc,1,d]
    //   comb     [b,s,hc,hc] --unsqueeze(-1)--> [b,s,hc,hc,1]
    //   相乘 -> [b,s,hc,hc,d]；**sum(dim=2) 消掉的是第一个 hc 轴**
    //   => out[j][d] = post[j] * x[d] + Σ_i comb[i][j] * residual[i][d]
    //
    // 也就是说 comb 是**列索引**（combᵀ），不是行索引。
    //
    // 这里原来写成了行索引（Σ_k comb[j][k]），与参考不一致：
    //   * 本文件的 Sinkhorn 最后一步是 comb /= comb.sum(dim=0)（**列**归一，列和=1）。
    //     列和恒为 1 只有在「按列加权」时才构成凸组合；按行加权会用 1±0.02 的权重去混。
    //   * 实测（DSpark 侧用 torch 直接跑参考表达式判定）：行索引差 0.7678、
    //     列索引差 0.0（逐位）；两种读法在残差流上最大差 4.5e-3 相对。
    // 40 层残差混合每层 ~0.5% 会累积，所以必须按列。
    for (int32_t j = 0; j < hc_mult; ++j) {
        const float pj = post[j];
        float* dst = out + static_cast<int64_t>(j) * dim;
        for (int32_t d = 0; d < dim; ++d) dst[d] = pj * x[d];
    }

    // 按列加权：out[j] += comb[i][j] * residual[i]
    for (int32_t i = 0; i < hc_mult; ++i) {
        const float* comb_row = comb + static_cast<size_t>(i) * hc_mult;
        const float* src = residual + static_cast<int64_t>(i) * dim;
        for (int32_t j = 0; j < hc_mult; ++j) {
            const float c = comb_row[j];
            if (c == 0.0f) continue;
            float* dst = out + static_cast<int64_t>(j) * dim;
            for (int32_t d = 0; d < dim; ++d) dst[d] += c * src[d];
        }
    }
}

}  // namespace dsv41
