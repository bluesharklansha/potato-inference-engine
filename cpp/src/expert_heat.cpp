// ============================================================================
// expert_heat.cpp
// ============================================================================
#include "expert_heat.hpp"

#include <algorithm>
#include <sstream>

namespace dsv41 {

namespace {
inline int64_t make_key(int32_t layer, int32_t expert) {
    return static_cast<int64_t>(layer) * 4096 + expert;
}
}  // namespace

void ExpertHeat::observe(int32_t layer, const int32_t* experts, int32_t n) {
    if (!experts || n <= 0) return;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t e = experts[i];
        if (e < 0 || e >= 4096) continue;
        ++heat_[make_key(layer, e)];
    }
    observations_ += n;
}

uint32_t ExpertHeat::count_of(int32_t layer, int32_t expert) const {
    auto it = heat_.find(make_key(layer, expert));
    return it == heat_.end() ? 0 : it->second;
}

std::vector<std::pair<int32_t, int32_t>> ExpertHeat::by_heat_desc() const {
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(heat_.size());
    for (const auto& kv : heat_) {
        const int32_t layer = static_cast<int32_t>(kv.first / 4096);
        const int32_t expert = static_cast<int32_t>(kv.first % 4096);
        out.emplace_back(layer, expert);
    }
    std::sort(out.begin(), out.end(),
              [this](const std::pair<int32_t, int32_t>& a,
                     const std::pair<int32_t, int32_t>& b) {
                  return count_of(a.first, a.second) >
                         count_of(b.first, b.second);
              });
    return out;
}

void ExpertHeat::note_layer_touched(int32_t layer, int32_t n) {
    if (layer < 0 || n <= 0) return;
    auto it = layer_touched_.find(layer);
    if (it == layer_touched_.end()) {
        // 首次观测直接用当前值
        layer_touched_[layer] = static_cast<float>(n);
    } else {
        // EMA：alpha = 0.3
        it->second = 0.7f * it->second + 0.3f * static_cast<float>(n);
    }
}

int32_t ExpertHeat::layer_touched_avg(int32_t layer) const {
    auto it = layer_touched_.find(layer);
    if (it == layer_touched_.end()) return 0;
    const int32_t v = static_cast<int32_t>(it->second + 0.5f);
    return v > 0 ? v : 0;
}

std::string ExpertHeat::describe() const {
    std::ostringstream os;
    os << "专家热度: 观测 " << observations_ << " 次, 涉及 "
       << heat_.size() << " 个 (layer,expert)\n";
    if (!warmed_up()) {
        os << "  样本不足（需 " << kMinObservations << " 次），暂不做热/冷区分\n";
        return os.str();
    }
    const auto top = by_heat_desc();
    const size_t n = std::min<size_t>(5, top.size());
    if (n > 0) {
        os << "  最热 5 个:";
        for (size_t i = 0; i < n; ++i) {
            os << " (L" << top[i].first << ",E" << top[i].second
               << ")=" << count_of(top[i].first, top[i].second);
        }
        os << "\n";
    }
    return os.str();
}

void ExpertHeat::clear() {
    heat_.clear();
    observations_ = 0;
}

}  // namespace dsv41
