// ============================================================================
// expert_layout.cpp
// ============================================================================
#include "expert_layout.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace dsv41 {

namespace {

constexpr int64_t kMiB = 1024LL * 1024LL;

// ---- 实测常量（2026-10-23，解析真实 GGUF 得到）----
//
// 这些数字不是估算，是从 unsloth 的 GGUF 头部读出张量形状与类型后
// 按 GGML 块结构精确计算得出的：
//   IQ1_S : 每块 256 元素 / 50 字节
//   IQ2_XS: 每块 256 元素 / 74 字节
//   IQ2_XXS:每块 256 元素 / 66 字节
//   MXFP4 : 每块  32 元素 / 17 字节
//
// 三层张量元素数：
//   gate/up: 5120 * 2304 * 384
//   down   : 2304 * 5120 * 384

constexpr int64_t kGateUpElems = 5120LL * 2304 * 384;
constexpr int64_t kDownElems   = 2304LL * 5120 * 384;

enum class Q { IQ1_S, IQ2_XS, IQ2_XXS, MXFP4 };

constexpr int64_t block_elems(Q q) noexcept {
    switch (q) {
        case Q::IQ1_S:   return 256;
        case Q::IQ2_XS:  return 256;
        case Q::IQ2_XXS: return 256;
        case Q::MXFP4:   return 32;
    }
    return 256;
}

constexpr int64_t block_bytes(Q q) noexcept {
    switch (q) {
        case Q::IQ1_S:   return 50;
        case Q::IQ2_XS:  return 74;
        case Q::IQ2_XXS: return 66;
        case Q::MXFP4:   return 17;
    }
    return 50;
}

/// 一个张量在给定量化下的字节数
int64_t tensor_bytes(int64_t n_elems, Q q) {
    const int64_t be = block_elems(q);
    const int64_t bb = block_bytes(q);
    if (n_elems % be != 0) {
        throw std::invalid_argument(
            "张量元素数与块大小不整除，量化类型可能有误");
    }
    return (n_elems / be) * bb;
}

/// 一层三个专家张量的总字节（gate/up/down 各自指定类型）
int64_t layer_bytes(Q down_q, Q gate_q, Q up_q) {
    return tensor_bytes(kDownElems, down_q) +
           tensor_bytes(kGateUpElems, gate_q) +
           tensor_bytes(kGateUpElems, up_q);
}

/// 常见情形：gate 与 up 同类型
int64_t layer_bytes(Q down_q, Q gateup_q) {
    return layer_bytes(down_q, gateup_q, gateup_q);
}

}  // namespace

std::string UniformLayout::describe() const {
    std::ostringstream os;
    os << "定长布局：每专家 " << static_cast<double>(bytes_) / 1e6
       << " MB（快速路径，无装箱）";
    return os.str();
}

VarLayout::VarLayout(std::vector<int64_t> per_layer_bytes)
    : per_layer_(std::move(per_layer_bytes)) {
    if (per_layer_.empty()) {
        throw std::invalid_argument("VarLayout 需要至少一层");
    }
}

std::string VarLayout::describe() const {
    auto [lo, hi] = min_max();
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);
    os << "变长布局：" << per_layer_.size() << " 层，";
    if (lo == hi) {
        os << "各层一致 " << static_cast<double>(lo) / 1e6
           << " MB/专家（虽为变长结构但实际定值）";
    } else {
        os << "各层不同 " << static_cast<double>(lo) / 1e6 << " ~ "
           << static_cast<double>(hi) / 1e6 << " MB/专家（需装箱）";
    }
    return os.str();
}

int64_t VarLayout::total_bytes(int32_t n_experts) const {
    int64_t t = 0;
    for (int64_t b : per_layer_) t += b * n_experts;
    return t;
}

std::pair<int64_t, int64_t> VarLayout::min_max() const {
    const auto mm = std::minmax_element(per_layer_.begin(), per_layer_.end());
    return {*mm.first, *mm.second};
}

std::unique_ptr<ExpertLayout> make_layout(const ModelConfig& cfg,
                                          const QuantFormat& fmt) {
    const int32_t n_experts = cfg.n_routed_experts;
    const int32_t n_layers = cfg.num_hidden_layers;

    // ---- UD-IQ1_S：**看起来定长，其实不是** ----
    //
    // 名字里没有 "动态" 的暗示，但 UD 的 Dynamic 量化在同一层内也会换类型。
    // 实测（解析全部四个 tensor 分片后汇总）：
    //
    //   blk.0-19    gate/up/down 全 IQ1_S         -> 6.912 MB/专家
    //   blk.20-29   gate/up=IQ1_S, down=IQ2_XXS  -> 7.649 MB/专家
    //   blk.30-34   全 IQ2_XXS                     -> 9.124 MB/专家
    //   blk.35-38   gate/up=IQ1_S, down=IQ2_XXS  -> 7.649 MB/专家
    //   blk.39      全 IQ2_XXS                     -> 9.124 MB/专家
    //
    // 40 层专家合计 107.31 GiB，与加载器统计的
    // IQ1_S(72.51) + IQ2_XXS(34.80) 精确相等 —— 这就是验证。
    if (fmt.name == "UD-IQ1_S") {
        std::vector<int64_t> per_layer(static_cast<size_t>(n_layers), 0);
        for (int32_t l = 0; l < n_layers; ++l) {
            Q gate, up, down;
            if (l < 20) {
                gate = up = down = Q::IQ1_S;
            } else if (l < 30) {
                gate = up = Q::IQ1_S;
                down = Q::IQ2_XXS;
            } else if (l < 35) {
                gate = up = down = Q::IQ2_XXS;
            } else if (l < 39) {
                gate = up = Q::IQ1_S;
                down = Q::IQ2_XXS;
            } else {
                gate = up = down = Q::IQ2_XXS;
            }
            per_layer[static_cast<size_t>(l)] =
                layer_bytes(down, gate, up) / n_experts;
        }
        return std::make_unique<VarLayout>(std::move(per_layer));
    }

    // ---- UD-IQ3_XXS：同样变长 ----
    // blk.0-1  : down@MXFP4, gate/up@IQ2_XS
    // blk.2+   : down@MXFP4, gate/up@IQ2_XXS
    if (fmt.name == "UD-IQ3_XXS") {
        std::vector<int64_t> per_layer(static_cast<size_t>(n_layers), 0);
        for (int32_t l = 0; l < n_layers; ++l) {
            const Q gateup = (l <= 1) ? Q::IQ2_XS : Q::IQ2_XXS;
            per_layer[static_cast<size_t>(l)] =
                layer_bytes(Q::MXFP4, gateup) / n_experts;
        }
        return std::make_unique<VarLayout>(std::move(per_layer));
    }

    // ---- 其他格式：名义 bpw 定长 ----
    // 未实测，走定长是保守选择：可能低估方差，但不会算错总量。
    const int64_t per_expert = static_cast<int64_t>(
        static_cast<double>(cfg.params_per_expert()) *
        fmt.bits_per_weight / 8.0);
    return std::make_unique<UniformLayout>(per_expert);
}

}  // namespace dsv41
