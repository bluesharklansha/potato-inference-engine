// ============================================================================
// tokenizer.cpp
// ============================================================================
#include "tokenizer.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>

namespace dsv41 {

namespace {

/// 构建 GPT-2 的字节到 unicode 映射。
///
/// 规则（来自 GPT-2 原始实现）：
///   可打印字节（'!'..'~', 0xA1..0xAC, 0xAE..0xFF）映射到自己
///   其余字节映射到 256 之后的 Unicode 区段，按出现顺序分配
///
/// 映射表是 256 项的字符串数组（每项 1~3 字节的 UTF-8），
/// 不是单个字符串。
struct Gpt2Tables {
    std::array<std::string, 256> byte_to_uni;
    std::unordered_map<std::string, uint8_t> uni_to_byte;
};

const Gpt2Tables& gpt2_tables() {
    static const Gpt2Tables tab = [] {
        Gpt2Tables t;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 0x21 && b <= 0x7E) ||
                (b >= 0xA1 && b <= 0xAC) ||
                (b >= 0xAE && b <= 0xFF);
            int cp;
            if (printable) {
                cp = b;
            } else {
                cp = 256 + n;
                ++n;
            }
            // 编码到 UTF-8
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            t.byte_to_uni[static_cast<size_t>(b)] = s;
            t.uni_to_byte[s] = static_cast<uint8_t>(b);
        }
        return t;
    }();
    return tab;
}

/// 字符分类，对应 GPT-2 正则里的 \p{L} / \p{N} / \s
struct CharClass {
    bool is_space;
    bool is_letter;
    bool is_digit;
    int bytes;   // 该字符在本编码里占几个字节
};

/// 解析一个 UTF-8 字符并分类。
///
/// 简化策略：CJK 与拉丁字母都算 letter；其余按是否 ASCII 判断。
/// 这不完全等价于 Unicode \p{L}，但对 CJK + 英文混合文本足够。
CharClass classify(const uint8_t* p, size_t remain) {
    CharClass c{false, false, false, 1};
    if (remain == 0) return c;

    const uint8_t b = p[0];
    if (b < 0x80) {
        c.is_space = (b == ' ' || b == '\t' || b == '\n' || b == '\r' ||
                      b == '\v' || b == '\f');
        c.is_letter = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
                      b == '_';
        c.is_digit = (b >= '0' && b <= '9');
        c.bytes = 1;
        return c;
    }

    // 多字节 UTF-8：先算长度
    int len = 1;
    if ((b & 0xE0) == 0xC0) len = 2;
    else if ((b & 0xF0) == 0xE0) len = 3;
    else if ((b & 0xF8) == 0xF0) len = 4;
    if (static_cast<size_t>(len) > remain) len = static_cast<int>(remain);
    c.bytes = len;

    // 粗略判断：3 字节开头 0xE0-0xEF 多为 CJK，视为 letter；
    // 4 字节开头 0xF0 以上（emoji 等）既非字母也非数字
    if (len == 3) {
        c.is_letter = true;
    } else if (len == 4) {
        c.is_letter = false;
    } else {
        c.is_letter = false;
    }
    return c;
}

}  // namespace

const std::array<std::string, 256>& gpt2_byte_to_unicode() {
    return gpt2_tables().byte_to_uni;
}

const std::unordered_map<std::string, uint8_t>& gpt2_unicode_to_byte() {
    return gpt2_tables().uni_to_byte;
}

bool Tokenizer::build(const GgufLoader& loader, std::string* error) {
    const auto& tokens = loader.meta_str_array("tokenizer.ggml.tokens");
    if (tokens.empty()) {
        if (error) *error = "GGUF 里没有 tokenizer.ggml.tokens 或为空";
        return false;
    }

    const auto& merges = loader.meta_str_array("tokenizer.ggml.merges");
    if (merges.empty()) {
        if (error) *error = "GGUF 里没有 tokenizer.ggml.merges 或为空";
        return false;
    }

    id_to_token_.assign(tokens.begin(), tokens.end());
    token_to_id_.clear();
    token_to_id_.reserve(tokens.size() * 2);
    for (size_t i = 0; i < tokens.size(); ++i) {
        // 同名字符串只会有一个 id（vocab 本身唯一）
        token_to_id_.emplace(tokens[i], static_cast<int32_t>(i));
    }

    // merges 形如 "Ġ t"，按出现顺序编号即优先级（越小越优先）
    merge_rank_.clear();
    merge_rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_rank_.emplace(merges[i], static_cast<int32_t>(i));
    }

    // token_type：3 = 控制/特殊，其余为普通
    special_.assign(tokens.size(), 0);
    const auto& types = loader.meta_int_array("tokenizer.ggml.token_type");
    if (!types.empty()) {
        const size_t n = std::min(types.size(), special_.size());
        for (size_t i = 0; i < n; ++i) {
            if (types[i] == 3 || types[i] == 4) special_[i] = 1;
        }
    }

    bos_id_ = static_cast<int32_t>(
        loader.meta_int("tokenizer.ggml.bos_token_id", 0));
    eos_id_ = static_cast<int32_t>(
        loader.meta_int("tokenizer.ggml.eos_token_id", 1));
    return true;
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = text.size();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(text.data());

    while (i < n) {
        const CharClass c = classify(p + i, n - i);

        // 空白单独成段（保守做法，不做 " ?word" 的粘连优化）
        if (c.is_space) {
            size_t j = i;
            while (j < n) {
                const CharClass d = classify(p + j, n - j);
                if (!d.is_space) break;
                j += static_cast<size_t>(d.bytes);
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        if (c.is_letter) {
            size_t j = i;
            while (j < n) {
                const CharClass d = classify(p + j, n - j);
                if (!d.is_letter) break;
                j += static_cast<size_t>(d.bytes);
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        if (c.is_digit) {
            size_t j = i;
            while (j < n) {
                const CharClass d = classify(p + j, n - j);
                if (!d.is_digit) break;
                j += static_cast<size_t>(d.bytes);
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 符号：连续同类
        size_t j = i;
        while (j < n) {
            const CharClass d = classify(p + j, n - j);
            if (d.is_space || d.is_letter || d.is_digit) break;
            j += static_cast<size_t>(d.bytes);
        }
        if (j == i) j = i + static_cast<size_t>(c.bytes);
        out.push_back(text.substr(i, j - i));
        i = j;
    }
    return out;
}

void Tokenizer::bpe_merge(const std::string& piece,
                          std::vector<int32_t>* out) const {
    if (piece.empty()) return;

    // 先按字节映射成 unicode 字符，再逐字符查 token
    std::vector<std::string> syms;
    const auto& b2u = gpt2_byte_to_unicode();
    for (unsigned char ch : piece) {
        syms.push_back(b2u[static_cast<size_t>(ch)]);
    }

    // 贪心合并：每轮找 rank 最小的相邻对
    while (syms.size() > 1) {
        int best_rank = INT32_MAX;
        size_t best_at = SIZE_MAX;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const std::string key = syms[i] + " " + syms[i + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_at = i;
            }
        }
        if (best_at == SIZE_MAX) break;

        syms[best_at] += syms[best_at + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
        // rank 每轮都会变，必须重新扫（正确性优先于速度）
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out->push_back(it->second);
        }
        // 查不到就丢弃：真实实现应回落到 <unk>，
        // 但 V4.1 的 vocab 覆盖全部字节映射，理论上不会缺
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (!ready()) return out;
    for (const auto& piece : pre_tokenize(text)) {
        bpe_merge(piece, &out);
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    const auto& u2b = gpt2_unicode_to_byte();
    for (int32_t id : ids) {
        if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) continue;
        const std::string& tok = id_to_token_[static_cast<size_t>(id)];
        // 逐字符还原字节
        size_t i = 0;
        while (i < tok.size()) {
            const uint8_t b = static_cast<uint8_t>(tok[i]);
            int len = 1;
            if ((b & 0xE0) == 0xC0) len = 2;
            else if ((b & 0xF0) == 0xE0) len = 3;
            else if ((b & 0xF8) == 0xF0) len = 4;
            if (i + static_cast<size_t>(len) > tok.size())
                len = static_cast<int>(tok.size() - i);
            const std::string ch = tok.substr(i, static_cast<size_t>(len));
            auto it = u2b.find(ch);
            if (it != u2b.end()) {
                s.push_back(static_cast<char>(it->second));
            }
            i += static_cast<size_t>(len);
        }
    }
    return s;
}

int32_t Tokenizer::token_id(const std::string& tok) const {
    auto it = token_to_id_.find(tok);
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(special_.size())) return false;
    return special_[static_cast<size_t>(id)] != 0;
}

}  // namespace dsv41
