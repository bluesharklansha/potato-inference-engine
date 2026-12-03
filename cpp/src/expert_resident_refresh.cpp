// ============================================================================
//
//
// ============================================================================
#include "expert_resident_refresh.hpp"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

#include "expert_heat.hpp"
#include "expert_resident.hpp"

namespace dsv41 {

namespace {
constexpr int64_t kSlotsPerExpert = 3;
}

void ExpertResidentRefresher::init(const Config& cfg) {
    cfg_ = cfg;
    tokens_since_refresh_ = 0;
    stats_ = Stats{};
    resident_.clear();
}

int32_t ExpertResidentRefresher::on_token_end(ExpertResidentPool* pool,
                                              const ExpertHeat& heat,
                                              const Fetch& fetch,
                                              std::string* error) {
    if (!ready() || pool == nullptr || !pool->ready()) return 0;
    ++tokens_since_refresh_;
    if (tokens_since_refresh_ < cfg_.every_tokens) return 0;
    tokens_since_refresh_ = 0;
    return refresh_now(pool, heat, fetch, error);
}

int32_t ExpertResidentRefresher::refresh_now(ExpertResidentPool* pool,
                                             const ExpertHeat& heat,
                                             const Fetch& fetch,
                                             std::string* error) {
    if (!ready() || pool == nullptr || !pool->ready()) return 0;
    ++stats_.refresh_calls;
    stats_.last_swaps = 0;

    const auto in_vram = pool->resident_list();
    std::unordered_map<int64_t, int32_t> heat_of;
    {
        const auto ranked = heat.by_heat_desc();
        heat_of.reserve(ranked.size() + 1);
        for (size_t i = 0; i < ranked.size(); ++i) {
            const int64_t code =
                (static_cast<int64_t>(ranked[i].first) << 32) |
                static_cast<int64_t>(ranked[i].second);
            heat_of[code] = static_cast<int32_t>(
            static_cast<int32_t>(heat.count_of(ranked[i].first, ranked[i].second)));
        }
    }

    struct Entry {
        int32_t layer;
        int32_t expert;
        int32_t count;
    };
    std::vector<Entry> cold;
    cold.reserve(in_vram.size());
    std::unordered_map<int64_t, bool> in_vram_set;
    in_vram_set.reserve(in_vram.size() * 2 + 1);
    for (const auto& le : in_vram) {
        const int64_t code =
            (static_cast<int64_t>(le.first) << 32) |
            static_cast<int64_t>(le.second);
        in_vram_set[code] = true;
        auto it = heat_of.find(code);
        cold.push_back(
            Entry{le.first, le.second, it == heat_of.end() ? 0 : it->second});
    }
    std::sort(cold.begin(), cold.end(),
              [](const Entry& a, const Entry& b) { return a.count < b.count; });

    const auto ranked = heat.by_heat_desc();
    std::vector<Entry> hot_outside;
    hot_outside.reserve(ranked.size());
    for (const auto& le : ranked) {
        const int64_t code =
            (static_cast<int64_t>(le.first) << 32) |
            static_cast<int64_t>(le.second);
        if (in_vram_set.find(code) != in_vram_set.end()) continue;
        hot_outside.push_back(
            Entry{le.first, le.second,
                    static_cast<int32_t>(heat.count_of(le.first, le.second))});
    }

    if (hot_outside.empty() || cold.empty()) return 0;

    int32_t swaps = 0;
    const int32_t limit =
        (std::min)(cfg_.max_swaps, static_cast<int32_t>(cold.size()));
    for (int32_t i = 0; i < limit && i < static_cast<int32_t>(hot_outside.size());
         ++i) {
        const Entry& in = hot_outside[static_cast<size_t>(i)];
        const Entry& out = cold[static_cast<size_t>(i)];

        if (in.count < static_cast<int32_t>(cfg_.swap_ratio *
                                            static_cast<double>(
                                                (std::max)(out.count, 1)))) {
            break;
        }

        pool->evict(out.layer, out.expert);
        ++stats_.swapped_out;

        bool ok = true;
        for (int32_t tag = 0; tag < 3; ++tag) {
            const void* src = nullptr;
            int64_t bytes = 0;
            if (!fetch(in.layer, in.expert, tag, &src, &bytes)) {
                ok = false;
                break;
            }
            if (pool->ensure_resident(in.layer, in.expert, tag, src, bytes,
                                      nullptr) == nullptr) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ++swaps;
            ++stats_.swapped_in;
        } else if (error) {
            *error = ":  (" + std::to_string(in.layer) + "," +
                     std::to_string(in.expert) + ") ";
            break;
        }
    }

    stats_.last_swaps = swaps;
    (void)kSlotsPerExpert;
    return swaps;
}

void ExpertResidentRefresher::rebuild_resident_set(ExpertResidentPool* pool) {
    resident_.clear();
    if (pool == nullptr || !pool->ready()) return;
    for (const auto& le : pool->resident_list()) {
        const int32_t code =
            (le.first << 16) | (le.second & 0xFFFF);
        resident_.insert(code);
    }
}

std::string ExpertResidentRefresher::describe() const {
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  ": %lld ,  %lld,  %lld,  %d \n"
                  "   %d token ,  %.1fx ,  %d\n",
                  static_cast<long long>(stats_.refresh_calls),
                  static_cast<long long>(stats_.swapped_in),
                  static_cast<long long>(stats_.swapped_out), stats_.last_swaps,
                  cfg_.every_tokens, cfg_.swap_ratio, cfg_.max_swaps);
    return buf;
}

}  // namespace dsv41
