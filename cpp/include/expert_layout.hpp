// ============================================================================
// expert_layout.hpp —— 专家权重的真实字节布局
//
// 背景：放置算法原先把「一个专家 = 一个固定大小」当公理。这对
// 非动态量化成立，但对 Unsloth Dynamic (UD) 不成立——UD 逐层甚至逐张量
// 选择位宽。
//
// 实测（2026-10-23，解析真实 GGUF）：
//
//   UD-IQ1_S  （17 个专家层，全部一致）
//     ffn_down/gate/up @ IQ1_S，每层 2654.21 MB，单专家 6.91 MB
//
//   UD-IQ3_XXS（层间不一致）
//     blk.0-1 : down@MXFP4 + gate/up@IQ2_XS   -> 5025.30 MB/层  12.478 MB/专家
//     blk.2+  : down@MXFP4 + gate/up@IQ2_XXS  -> 4742.18 MB/层  12.348 MB/专家
//
// 所以本模块提供两种布局：
//   UniformLayout —— 所有槽位同尺寸，放置走「一次除法」，零额外开销
//   VarLayout     —— 逐 (layer,expert) 尺寸，放置走装箱
//
// 设计意图：**数据结构从第一天就支持变长**，但定长格式不付装箱成本。
// 这避免了「为将来重构」的额外工作，也不用现在就吃复杂度。
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dsv41_config.hpp"

namespace dsv41 {

/// 专家槽位的几何信息：它在显存/内存里占多长的连续区间。
///
/// offset 是相对「该层该专家的起始位置」的偏移，用于按需搬运时定位切片。
/// 对 GGUF 里 (5120,2304,384) 这种三维张量，专家 e 的起点是 e * stride，
/// 所以同一层内各专家的 stride 相同，offset 就是 e * stride。
struct SlotGeometry {
    int64_t offset = 0;   // 规划内部的逻辑位置，不必然是文件偏移
    int64_t length = 0;   // 字节数
};

/// 专家布局接口。
///
/// 关键约束：查询必须是 **O(1)**。调度热路径上每 token 每层都要问
/// 「第 L 层第 E 个专家多大」，不能有哈希查找或分支遍历。
class ExpertLayout {
public:
    virtual ~ExpertLayout() = default;

    /// 该布局是否为定长。定长时放置器可走快速路径。
    [[nodiscard]] virtual bool is_uniform() const noexcept = 0;

    /// 定长布局下的统一尺寸。非定长时返回 -1。
    [[nodiscard]] virtual int64_t uniform_bytes() const noexcept = 0;

    /// 第 layer 层第 expert 个专家的字节数。O(1)。
    [[nodiscard]] virtual int64_t bytes_of(int32_t layer,
                                           int32_t expert) const noexcept = 0;

    /// 整体描述，用于日志。
    [[nodiscard]] virtual std::string describe() const = 0;
};

/// 定长布局：所有专家同尺寸。
///
/// UD-IQ1_S、Q2_K 等统一量化格式走这条路径。
/// 每次查询就是一次乘法，无分支。
class UniformLayout final : public ExpertLayout {
public:
    explicit UniformLayout(int64_t bytes) noexcept : bytes_(bytes) {}

    [[nodiscard]] bool is_uniform() const noexcept override { return true; }
    [[nodiscard]] int64_t uniform_bytes() const noexcept override {
        return bytes_;
    }
    [[nodiscard]] int64_t bytes_of(int32_t /*layer*/,
                                   int32_t /*expert*/) const noexcept override {
        return bytes_;
    }
    [[nodiscard]] std::string describe() const override;

private:
    int64_t bytes_;
};

/// 变长布局：层间尺寸可不同，层内同尺寸。
///
/// 这覆盖了 UD 格式的实际情况——位宽按**层**变化，但同一层内
/// 384 个专家的字节数是一致的（因为它们是同一个三维张量的切片）。
///
/// 用 per-layer 数组而不是 per-(layer,expert) 二维表：
///   内存：40 个 int64 = 320 B，而不是 15360 个
///   查询：一次数组索引，无哈希
/// 如果将来出现层内专家也不同尺寸，再扩展成真正的二维表。
class VarLayout final : public ExpertLayout {
public:
    /// per_layer_bytes 必须长度等于层数。
    explicit VarLayout(std::vector<int64_t> per_layer_bytes);

    [[nodiscard]] bool is_uniform() const noexcept override { return false; }
    [[nodiscard]] int64_t uniform_bytes() const noexcept override { return -1; }

    [[nodiscard]] int64_t bytes_of(int32_t layer,
                                    int32_t expert) const noexcept override {
        (void)expert;  // 层内同尺寸
        if (layer < 0 || layer >= static_cast<int32_t>(per_layer_.size()))
            return 0;
        return per_layer_[static_cast<size_t>(layer)];
    }

    [[nodiscard]] std::string describe() const override;

    /// 总字节数，用于容量核算。
    [[nodiscard]] int64_t total_bytes(int32_t n_experts) const;

    /// 最小/最大层字节，用于判断离散度。
    [[nodiscard]] std::pair<int64_t, int64_t> min_max() const;

private:
    std::vector<int64_t> per_layer_;
};

/// 从量化格式构造布局。
///
/// 对已知的 UD 格式使用实测常量；对统一格式用名义 bpw 算。
/// 未知格式抛 std::invalid_argument——不猜。
std::unique_ptr<ExpertLayout> make_layout(const ModelConfig& cfg,
                                          const QuantFormat& fmt);

}  // namespace dsv41
