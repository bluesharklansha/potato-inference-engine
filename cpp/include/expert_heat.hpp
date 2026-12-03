// ============================================================================
// expert_heat.hpp —— 专家访问热度表
//
// 用途：用户要求「剩余显存填满专家，优先填充被换走概率小的」。
//   「被换走概率小」= 访问频次高 = 热专家。
//
// 数据来源：每次 MoE 路由后记录命中的专家，累计频次。
//   单 token 只有 6 个专家，所以前几个 token 的统计很稀疏；
//   但路由有强局部性（同一类 token 反复选同一批专家），
//   累计几十个 token 后分布就稳定了。
//
// 冷启动策略：
//   还没有统计时（样本数 < 阈值），不做热/冷区分，
//   按张量顺序填充 —— 与之前行为一致。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

/// 专家热度统计
class ExpertHeat {
public:
    /// 记录一次路由命中
    void observe(int32_t layer, const int32_t* experts, int32_t n);

    /// 该专家的累计命中次数（0 表示从未命中）
    [[nodiscard]] uint32_t count_of(int32_t layer, int32_t expert) const;

    /// 是否已有足够样本做热/冷区分
    ///
    /// 阈值取 200 次观测：单个 token 有 6x40=240 次，
    /// 大约一个 token 之后就有统计，但分布还不稳；
    /// 所以默认要求 2 个 token 以上。
    [[nodiscard]] bool warmed_up() const noexcept {
        return observations_ >= kMinObservations;
    }

    /// 所有 (layer, expert) 按热度降序排列
    ///
    /// 只返回命中过的，未命中过的排在最后（由调用方补）
    [[nodiscard]] std::vector<std::pair<int32_t, int32_t>> by_heat_desc()
        const;

    [[nodiscard]] int64_t observations() const noexcept { return observations_; }
    [[nodiscard]] size_t distinct_experts() const noexcept { return heat_.size(); }

    /// 每层最近一次观测触达的专家数
    ///
    /// 用户原话「层内预取则是找到最适m值」。
    /// 各层路由集中度不同：层 0 分散（实测 24 token 触达 62 个），
    /// 深层集中。三区的 m 应该按层调整，而不是全局一个值。
    [[nodiscard]] int32_t layer_touched_avg(int32_t layer) const;

    /// 记录本层本次触达的专家数（每次 MoE 前向调用一次）
    void note_layer_touched(int32_t layer, int32_t n);

    [[nodiscard]] std::string describe() const;

    void clear();

private:
    static constexpr int64_t kMinObservations = 480;   // 约 2 个 token

    /// key = layer * 4096 + expert（expert < 4096 足够）
    std::unordered_map<int64_t, uint32_t> heat_;
    int64_t observations_ = 0;

    /// 每层触达数的指数滑动平均（alpha = 0.3）
    /// 跟随路由变化，但又不会被单个 token 的抖动带偏。
    std::unordered_map<int32_t, float> layer_touched_;
};

}  // namespace dsv41
