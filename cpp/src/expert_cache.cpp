// ============================================================================
// expert_cache.cpp
// ============================================================================
#include "expert_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace dsv41 {

bool ExpertCache::init(const ExpertCacheConfig& cfg, std::string* error) {
    if (cfg.unit_capacity.empty()) {
        if (error) *error = "ExpertCache: unit_capacity 为空";
        return false;
    }
    for (int64_t c : cfg.unit_capacity) {
        if (c <= 0) {
            if (error) *error = "ExpertCache: 某 unit 容量 <= 0";
            return false;
        }
    }
    if (cfg.prefetch_budget < 0.0f || cfg.prefetch_budget > 1.0f) {
        if (error) *error = "ExpertCache: prefetch_budget 应在 [0,1]";
        return false;
    }

    cfg_ = cfg;
    const size_t n = cfg_.unit_capacity.size();
    lru_.assign(n, {});
    used_bytes_.assign(n, 0);
    stats_ = ExpertCacheStats{};
    stats_.per_unit_load.assign(n, 0);
    map_.clear();
    trans_ = TransitionTable{};
    tick_ = 0;
    prev_routed_.clear();
    prev_layer_ = -1;

    PrefetchConfig pc;
    pc.bandwidth_budget = cfg_.prefetch_budget;
    prefetcher_ = SpeculativePrefetcher(pc);
    return true;
}

void ExpertCache::reset() {
    map_.clear();
    for (auto& l : lru_) l.clear();
    std::fill(used_bytes_.begin(), used_bytes_.end(), 0);
    tick_ = 0;
    stats_.lookups = stats_.hits = stats_.misses = 0;
    stats_.evictions = stats_.loaded_bytes = 0;
    stats_.prefetch_issued = stats_.prefetch_hit = 0;
    std::fill(stats_.per_unit_load.begin(), stats_.per_unit_load.end(), 0);
}

int32_t ExpertCache::lookup(int32_t layer, int32_t expert) {
    ++stats_.lookups;
    const ExpertKey k{layer, expert};
    auto it = map_.find(k);
    if (it == map_.end()) {
        ++stats_.misses;
        return -1;
    }
    ++stats_.hits;
    it->second.last_used = ++tick_;

    // 移到该 unit 的 LRU 链尾（最近使用）
    const int32_t u = it->second.unit;
    if (u >= 0 && u < static_cast<int32_t>(lru_.size())) {
        auto& lst = lru_[static_cast<size_t>(u)];
        lst.remove(k);
        lst.push_back(k);
    }
    return it->second.unit;
}

int32_t ExpertCache::pick_unit(int64_t bytes) const {
    // 选「剩余容量最多」的 unit。
    //
    // 这样同一层内的 6 个专家会自然分散到不同卡上 ——
    // 这就是用户要的「拆专家到不同卡（并联）而不是拆层（串联）」。
    int32_t best = -1;
    int64_t best_free = -1;
    for (size_t i = 0; i < cfg_.unit_capacity.size(); ++i) {
        const int64_t free = cfg_.unit_capacity[i] - used_bytes_[i];
        if (free < bytes) continue;
        if (free > best_free) {
            best_free = free;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

void ExpertCache::evict_lru(int32_t unit, int64_t need_bytes) {
    if (!cfg_.enable_eviction) return;
    if (unit < 0 || unit >= static_cast<int32_t>(lru_.size())) return;

    auto& lst = lru_[static_cast<size_t>(unit)];
    while (used_bytes_[static_cast<size_t>(unit)] + need_bytes >
               cfg_.unit_capacity[static_cast<size_t>(unit)] &&
           !lst.empty()) {
        const ExpertKey victim = lst.front();
        lst.pop_front();
        auto it = map_.find(victim);
        if (it != map_.end()) {
            used_bytes_[static_cast<size_t>(unit)] -= it->second.bytes;
            map_.erase(it);
            ++stats_.evictions;
        }
    }
}

int32_t ExpertCache::insert(int32_t layer, int32_t expert, int64_t bytes) {
    if (bytes <= 0) return -1;
    const ExpertKey k{layer, expert};

    // 已在缓存：刷新
    auto it = map_.find(k);
    if (it != map_.end()) {
        it->second.last_used = ++tick_;
        return it->second.unit;
    }

    int32_t u = pick_unit(bytes);
    if (u < 0) {
        // 没有 unit 装得下：先尝试驱逐后重试
        for (size_t i = 0; i < cfg_.unit_capacity.size(); ++i) {
            if (cfg_.unit_capacity[i] < bytes) continue;   // 单专家都装不下
            evict_lru(static_cast<int32_t>(i), bytes);
            if (cfg_.unit_capacity[i] - used_bytes_[i] >= bytes) {
                u = static_cast<int32_t>(i);
                break;
            }
        }
    }
    if (u < 0) return -1;   // 真的装不下

    CachedExpert ce;
    ce.key = k;
    ce.unit = u;
    ce.bytes = bytes;
    ce.last_used = ++tick_;

    map_[k] = ce;
    lru_[static_cast<size_t>(u)].push_back(k);
    used_bytes_[static_cast<size_t>(u)] += bytes;
    stats_.loaded_bytes += bytes;
    if (u < static_cast<int32_t>(stats_.per_unit_load.size())) {
        ++stats_.per_unit_load[static_cast<size_t>(u)];
    }
    return u;
}

void ExpertCache::observe_routing(int32_t layer,
                                  const std::vector<int32_t>& routed) {
    // 记录 **跨 token、同层** 的转移：
    //   (token t 的 layer 路由) -> (token t+1 的 layer 路由)
    //
    // 为什么不是「同 token 上一层 -> 本层」：
    //   1. 层与层之间路由相关性弱
    //   2. 层 N 算完时层 N+1 立刻要跑，预取来不及
    //
    // 而同层跨 token 就不一样：用户说过专家按 token 类型划分，
    // 相邻 token 类型相近 → 同层路由高度相关。
    // 时机也对：token t 第 N 层算完 → 预取 token t+1 第 N 层，
    // 中间还有 39 层的时间可以搬。
    auto it = last_token_routing_.find(layer);
    if (it != last_token_routing_.end() && !it->second.empty()) {
        trans_.observe(layer, it->second, routed);
    }
    last_token_routing_[layer] = routed;

    // 保留原字段语义（供 describe 用）
    prev_routed_ = routed;
    prev_layer_ = layer;
}

std::vector<PrefetchCandidate> ExpertCache::plan_prefetch(
    int32_t next_layer, const std::vector<int32_t>& prev_experts,
    int64_t available_bandwidth_bps, double step_seconds) {
    if (!cfg_.enable_prefetch) return {};
    if (prev_experts.empty()) return {};
    if (cfg_.expert_bytes <= 0) return {};

    // 转移表现在按 **层** 索引（同层跨 token），所以直接查本层。
    auto lt = trans_.table.find(next_layer);
    if (lt == trans_.table.end()) return {};

    auto cands = prefetcher_.plan(trans_, next_layer, prev_experts,
                                  cfg_.expert_bytes, available_bandwidth_bps,
                                  step_seconds);

    // 已经在缓存里的不需要预取
    std::vector<PrefetchCandidate> out;
    out.reserve(cands.size());
    for (const auto& c : cands) {
        const ExpertKey k{c.layer, c.expert};
        if (map_.find(k) != map_.end()) continue;   // 已驻留
        out.push_back(c);
    }

    stats_.prefetch_issued += static_cast<int64_t>(out.size());
    return out;
}

void ExpertCache::note_prefetch_result(int64_t issued, int64_t hit,
                                       int64_t bytes) {
    stats_.prefetch_hit += hit;
    prefetcher_.feedback(issued, hit, bytes, bytes - (hit > 0 ? bytes : 0));
}

std::string ExpertCache::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(1);
    if (!ready()) {
        os << "ExpertCache: 未初始化\n";
        return os.str();
    }

    os << "专家热缓存: " << cfg_.unit_capacity.size() << " 个 unit\n";
    for (size_t i = 0; i < cfg_.unit_capacity.size(); ++i) {
        const double cap_mib =
            static_cast<double>(cfg_.unit_capacity[i]) / (1024.0 * 1024.0);
        const double used_mib =
            static_cast<double>(used_bytes_[i]) / (1024.0 * 1024.0);
        os << "  unit " << i << ": " << used_mib << " / " << cap_mib
           << " MiB (" << lru_[i].size() << " 个专家)\n";
    }

    os << "  查询 " << stats_.lookups << " 次, 命中 " << stats_.hits
       << " (" << (stats_.hit_rate() * 100.0) << "%), 未命中 " << stats_.misses
       << "\n";
    os << "  驱逐 " << stats_.evictions << " 次, 累计载入 "
       << (static_cast<double>(stats_.loaded_bytes) / (1024.0 * 1024.0))
       << " MiB\n";

    if (cfg_.enable_prefetch) {
        os << "  预取: 发出 " << stats_.prefetch_issued << " 次, 命中 "
           << stats_.prefetch_hit << " ("
           << (stats_.prefetch_hit_rate() * 100.0) << "%), 门限 "
           << prefetcher_.confidence_threshold() << "\n";
    } else {
        os << "  预取: 未启用\n";
    }

    os << "  各 unit 承载:";
    for (int64_t v : stats_.per_unit_load) os << " " << v;
    os << "\n";
    return os.str();
}

}  // namespace dsv41
