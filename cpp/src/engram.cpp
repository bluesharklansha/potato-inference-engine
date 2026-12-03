// ============================================================================
// engram.cpp
// ============================================================================
#include "engram.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <sstream>

namespace dsv41 {

namespace {

/// IQ4_NL 的 16 个固定取值。
///
/// 这组数是 ggml 里 kvalues_iq4nl 的定义，属于格式的一部分
/// （不像 IQ1_S 的网格那样是拟合出的巨表）。
const float kIQ4NLValues[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f,
};

float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? 0.0f : std::numeric_limits<float>::infinity();
    } else {
        const uint32_t bits = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &bits, 4);
    }
    return sign ? -v : v;
}

}  // namespace

void dequant_iq4nl_row(const uint8_t* src, float* dst, int32_t n) {
    const int n_blocks = n / kIQ4NLBlockElems;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* p = src + static_cast<int64_t>(b) * kIQ4NLBlockBytes;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const float d = h2f(dh);

        const uint8_t* qs = p + 2;
        float* out = dst + static_cast<int64_t>(b) * kIQ4NLBlockElems;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            // 低 4 位是前半，高 4 位是后半
            out[j] = kIQ4NLValues[byte & 0x0F] * d;
            out[j + 16] = kIQ4NLValues[byte >> 4] * d;
        }
    }
}

bool EngramCache::attach(const uint8_t* data, int64_t total_rows,
                         int64_t capacity_bytes, std::string* error) {
    if (!data || total_rows <= 0) {
        if (error) *error = "engram 数据为空";
        return false;
    }
    data_ = data;
    total_rows_ = total_rows;
    capacity_bytes_ = capacity_bytes > 0
                          ? capacity_bytes
                          : total_rows * kEngramRowBytes;

    if (capacity_bytes_ < kEngramRowBytes) {
        capacity_bytes_ = kEngramRowBytes;
    }
    const int64_t slots = capacity_bytes_ / kEngramRowBytes;
    buffer_.assign(static_cast<size_t>(slots * kEngramRowBytes), 0);
    lru_.clear();
    entries_.clear();
    free_slots_.clear();
    next_slot_ = 0;
    stats_ = EngramCacheStats{};
    return true;
}

void EngramCache::reset() {
    lru_.clear();
    entries_.clear();
    free_slots_.clear();
    next_slot_ = 0;
    stats_ = EngramCacheStats{};
}

bool EngramCache::peek(int64_t index) const {
    return entries_.find(index) != entries_.end();
}

void EngramCache::evict_if_needed() {
    const int64_t max_slots =
        static_cast<int64_t>(buffer_.size()) / kEngramRowBytes;
    while (static_cast<int64_t>(entries_.size()) >= max_slots && !lru_.empty()) {
        const int64_t victim = lru_.back();
        lru_.pop_back();
        auto it = entries_.find(victim);
        if (it != entries_.end()) {
            free_slots_.push_back(it->second.slot);
            entries_.erase(it);
            ++stats_.evictions;
        }
    }
}

const uint8_t* EngramCache::row(int64_t index) {
    if (!data_ || index < 0 || index >= total_rows_) return nullptr;

    auto it = entries_.find(index);
    if (it != entries_.end()) {
        // 命中：提到 LRU 前端
        lru_.splice(lru_.begin(), lru_, it->second.pos);
        ++stats_.hits;
        return buffer_.data() + it->second.slot * kEngramRowBytes;
    }

    // 未命中：分配槽位
    evict_if_needed();
    int64_t slot;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        const int64_t max_slots =
            static_cast<int64_t>(buffer_.size()) / kEngramRowBytes;
        if (next_slot_ >= max_slots) return nullptr;  // 理论上不该发生
        slot = next_slot_++;
    }

    uint8_t* dst = buffer_.data() + slot * kEngramRowBytes;
    std::memcpy(dst, data_ + index * kEngramRowBytes, kEngramRowBytes);
    stats_.bytes_loaded += kEngramRowBytes;

    lru_.push_front(index);
    entries_[index] = Entry{lru_.begin(), slot};
    ++stats_.misses;
    return dst;
}

std::string EngramCache::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "engram 缓存：";
    if (!data_) {
        os << "未加载\n";
        return os.str();
    }
    const int64_t max_slots =
        static_cast<int64_t>(buffer_.size()) / kEngramRowBytes;
    os << entries_.size() << " / " << max_slots << " 行  "
       << static_cast<double>(resident_bytes()) / (1024.0 * 1024.0) << " MiB\n";
    os << "  命中 " << stats_.hits << "  未命中 " << stats_.misses
       << "  淘汰 " << stats_.evictions
       << "  命中率 " << (stats_.hit_rate() * 100.0) << "%\n";
    return os.str();
}

bool build_engram_tables(const GgufLoader& loader,
                         std::vector<EngramTable>* out,
                         std::string* error) {
    if (!out) return false;

    const TensorRef* t = loader.find("per_layer_token_embd.weight");
    if (!t) {
        if (error) *error = "找不到 per_layer_token_embd.weight";
        return false;
    }
    if (t->shape.size() != 2) {
        if (error) *error = "engram 张量应为 2 维";
        return false;
    }
    // shape = (head_dim, n_rows)
    const int64_t n_rows = t->shape[1];
    const int64_t head_dim = t->shape[0];
    if (head_dim != kEngramHeadDim) {
        if (error) {
            *error = "engram head_dim 应为 256，实际 " +
                     std::to_string(head_dim);
        }
        return false;
    }

    // 两张表按 config 的比例切分。
    // config: engram_num_embeddings = [384006168, 384016682]
    // 实测总行数 768022850 恰好等于两者之和。
    constexpr int64_t kT0 = 384006168;
    constexpr int64_t kT1 = 384016682;
    if (kT0 + kT1 != n_rows) {
        if (error) {
            *error = "表行数之和 " + std::to_string(kT0 + kT1) +
                     " 与实际总行数 " + std::to_string(n_rows) + " 不符";
        }
        return false;
    }

    const int64_t max_ngram = loader.meta_int("deepseek41.ple.ngram_size", 4);

    out->clear();
    EngramTable t0;
    t0.index = 0;
    t0.n_rows = kT0;
    t0.start_row = 0;
    t0.max_ngram = max_ngram;
    out->push_back(t0);

    EngramTable t1;
    t1.index = 1;
    t1.n_rows = kT1;
    t1.start_row = kT0;
    t1.max_ngram = max_ngram;
    out->push_back(t1);
    return true;
}

}  // namespace dsv41
