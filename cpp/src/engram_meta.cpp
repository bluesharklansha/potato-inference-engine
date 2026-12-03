// ============================================================================
// engram_meta.cpp
// ============================================================================
#include "engram_meta.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>

namespace dsv41 {

namespace {

const char* kTokenMap = "engram_token_map.weight";
const char* kPrimes = "engram_primes.weight";
const char* kOffsets = "engram_offsets.weight";
const char* kMultipliers = "engram_multipliers.weight";

bool read_i32(const GgufLoader& loader, const char* name,
              std::vector<int32_t>* out, std::string* error) {
    const TensorRef* t = loader.find(name);
    if (!t) return false;
    const uint8_t* base = loader.data(*t);
    if (!base) {
        if (error) *error = std::string(name) + " 数据指针为空";
        return false;
    }
    int64_t n = 1;
    for (int64_t d : t->shape) n *= d;
    if (t->n_bytes != n * 4) {
        if (error) {
            *error = std::string(name) + " 字节数与形状不符（期望 " +
                     std::to_string(n * 4) + "，实际 " +
                     std::to_string(t->n_bytes) + "）";
        }
        return false;
    }
    out->resize(static_cast<size_t>(n));
    std::memcpy(out->data(), base, static_cast<size_t>(n) * 4);
    return true;
}

bool read_i64(const GgufLoader& loader, const char* name,
              std::vector<int64_t>* out, std::string* error) {
    const TensorRef* t = loader.find(name);
    if (!t) return false;
    const uint8_t* base = loader.data(*t);
    if (!base) {
        if (error) *error = std::string(name) + " 数据指针为空";
        return false;
    }
    int64_t n = 1;
    for (int64_t d : t->shape) n *= d;
    if (t->n_bytes != n * 8) {
        if (error) {
            *error = std::string(name) + " 字节数与形状不符（期望 " +
                     std::to_string(n * 8) + "，实际 " +
                     std::to_string(t->n_bytes) + "）";
        }
        return false;
    }
    out->resize(static_cast<size_t>(n));
    std::memcpy(out->data(), base, static_cast<size_t>(n) * 8);
    return true;
}

}  // namespace

bool load_engram_meta(const GgufLoader& loader, EngramMeta* out,
                      std::string* error) {
    if (!out) return false;
    *out = EngramMeta{};

    const bool has_map = loader.find(kTokenMap) != nullptr;
    const bool has_primes = loader.find(kPrimes) != nullptr;
    const bool has_offsets = loader.find(kOffsets) != nullptr;
    const bool has_mult = loader.find(kMultipliers) != nullptr;

    const int present = static_cast<int>(has_map) + static_cast<int>(has_primes) +
                        static_cast<int>(has_offsets) +
                        static_cast<int>(has_mult);

    // 四个全缺席：老格式，参数在 KV 元数据里，这里不是错误
    if (present == 0) return false;

    // 部分存在：文件不完整，这是错误
    if (present != 4) {
        if (error) {
            *error = "engram 元数据张量不完整（token_map=" +
                     std::string(has_map ? "有" : "无") +
                     ", primes=" + std::string(has_primes ? "有" : "无") +
                     ", offsets=" + std::string(has_offsets ? "有" : "无") +
                     ", multipliers=" + std::string(has_mult ? "有" : "无") + "）";
        }
        return false;
    }

    if (!read_i32(loader, kTokenMap, &out->token_map, error)) return false;
    if (!read_i64(loader, kPrimes, &out->primes, error)) return false;
    if (!read_i64(loader, kOffsets, &out->offsets, error)) return false;
    if (!read_i64(loader, kMultipliers, &out->multipliers, error)) return false;

    // ---- 推导属性 ----
    // primes 的张量形状是 (24, 2) —— 但读出来是 48 个扁平元素。
    // 实测：前 24 个是 16000057..16000889，后 24 个是 16000477..160008xx
    // （另一组略大的素数）。两组各自对应一张表的 24 个桶。
    //
    // 所以 n_buckets 要从 offsets 反推：
    //   offsets 形状 (24, 2) -> 48 个元素 = 2 张表 x 24 桶
    // 这里用「每表首桶都是 0」这个性质来确定切分点。
    int32_t buckets = 0;
    for (int32_t k = 1; k <= static_cast<int32_t>(out->offsets.size()); ++k) {
        if (static_cast<int32_t>(out->offsets.size()) % k != 0) continue;
        const int32_t tables = static_cast<int32_t>(out->offsets.size()) / k;
        bool all_start_zero = true;
        for (int32_t tbl = 0; tbl < tables; ++tbl) {
            if (out->offsets[static_cast<size_t>(tbl) * k] != 0) {
                all_start_zero = false;
                break;
            }
        }
        if (all_start_zero) { buckets = k; break; }
    }
    if (buckets <= 0) {
        if (error) *error = "无法从 offsets 推断桶数（每表首桶都应为 0）";
        return false;
    }
    out->n_buckets = buckets;
    out->n_tables = static_cast<int32_t>(out->offsets.size()) / buckets;

    // primes 也应是 n_tables * n_buckets 个（每表一组）
    if (static_cast<int32_t>(out->primes.size()) !=
        out->n_tables * out->n_buckets) {
        if (error) *error = "primes 数量与 offsets 不符";
        return false;
    }

    int32_t mx = 0;
    for (int32_t v : out->token_map) {
        if (v > mx) mx = v;
    }
    out->compressed_vocab = mx + 1;

    // ---- 校验 ----
    // 乘数应为奇数且足够大（用作 n-gram 混合乘数）
    for (int64_t m : out->multipliers) {
        if (m <= 0) {
            if (error) *error = "multipliers 含非正值";
            return false;
        }
    }
    // 每张表内部，桶起始行应严格递增。
    //
    // 注意：**不能跨表比较**。实测布局是 (2, 24) 行优先：
    //   表0: 0, 16000057, 32000136, ...  368005705
    //   表1: 0, 16000477, 32000964, ...  368015793
    // 表1 从 0 重新开始，所以跨表看会「下降」。
    for (int32_t tbl = 0; tbl < out->n_tables; ++tbl) {
        const size_t base = static_cast<size_t>(tbl) *
                            static_cast<size_t>(out->n_buckets);
        if (out->offsets[base] != 0) {
            if (error) *error = "offsets 第 " + std::to_string(tbl) +
                                " 张表首桶应为 0";
            return false;
        }
        for (int32_t b = 1; b < out->n_buckets; ++b) {
            const int64_t prev = out->offsets[base + b - 1];
            const int64_t cur = out->offsets[base + b];
            if (cur <= prev) {
                if (error) *error = "offsets 第 " + std::to_string(tbl) +
                                    " 张表第 " + std::to_string(b) +
                                    " 桶不是递增";
                return false;
            }
        }
    }
    return true;
}

std::string describe_engram_meta(const EngramMeta& m) {
    std::ostringstream os;
    if (!m.valid()) {
        os << "engram 元数据: 未加载\n";
        return os.str();
    }
    os << "engram 元数据:\n";
    os << "  token_map    : " << m.token_map.size() << " 项，压缩词表 "
       << m.compressed_vocab << "\n";
    os << "  primes       : " << m.n_buckets << " 个（";
    if (m.n_buckets > 0) os << m.primes.front();
    if (m.n_buckets > 1) os << " .. " << m.primes.back();
    os << "）\n";
    os << "  offsets      : " << m.n_tables << " 张表 x " << m.n_buckets
       << " 桶\n";
    if (m.n_tables > 0 && m.n_buckets > 0) {
        os << "    表0 首桶起始行 " << m.offsets[0] << "\n";
        if (m.n_tables > 1) {
            const int64_t s1 = m.offsets[static_cast<size_t>(m.n_buckets)];
            os << "    表1 首桶起始行 " << s1 << "\n";
        }
    }
    os << "  multipliers  : " << m.multipliers.size() << " 个\n";
    return os.str();
}

}  // namespace dsv41
