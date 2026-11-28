#include "server/json_value.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dsv41 {
namespace server {

namespace {

const Json& null_json() {
    static const Json kNull;
    return kNull;
}

void append_utf8(std::string* out, uint32_t cp) {
    if (cp <= 0x7F) {
        out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool read_hex4(const std::string& s, size_t i, uint32_t* out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
        const char c = s[i + k];
        v <<= 4;
        if (c >= '0' && c <= '9') {
            v |= static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            v |= static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            v |= static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
    }
    *out = v;
    return true;
}

class Parser {
public:
    Parser(const std::string& t) : s_(t) {}

    bool run(Json* out, std::string* err) {
        skip_ws();
        if (!parse_value(out)) {
            if (err) *err = err_.empty() ? "JSON 解析失败" : err_;
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            if (err) *err = "JSON 尾部有多余内容";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool fail(const char* what) {
        if (err_.empty()) err_ = what;
        return false;
    }

    bool parse_value(Json* out) {
        skip_ws();
        if (pos_ >= s_.size()) return fail("JSON 意外结束");
        const char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            std::string v;
            if (!parse_string(&v)) return false;
            *out = Json::make_string(v);
            return true;
        }
        if (c == 't') {
            if (s_.compare(pos_, 4, "true") != 0) return fail("JSON 字面量错");
            pos_ += 4;
            *out = Json::make_bool(true);
            return true;
        }
        if (c == 'f') {
            if (s_.compare(pos_, 5, "false") != 0) return fail("JSON 字面量错");
            pos_ += 5;
            *out = Json::make_bool(false);
            return true;
        }
        if (c == 'n') {
            if (s_.compare(pos_, 4, "null") != 0) return fail("JSON 字面量错");
            pos_ += 4;
            *out = Json();
            return true;
        }
        return parse_number(out);
    }

    bool parse_object(Json* out) {
        ++pos_;  // {
        Json obj = Json::make_object();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            *out = obj;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("JSON 缺冒号");
            ++pos_;
            Json val;
            if (!parse_value(&val)) return false;
            obj.set(key, val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                *out = obj;
                return true;
            }
            return fail("JSON 对象未闭合");
        }
    }

    bool parse_array(Json* out) {
        ++pos_;  // [
        Json arr = Json::make_array();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            *out = arr;
            return true;
        }
        while (true) {
            Json val;
            if (!parse_value(&val)) return false;
            arr.push(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                *out = arr;
                return true;
            }
            return fail("JSON 数组未闭合");
        }
    }

    bool parse_string(std::string* out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("JSON 期望字符串");
        ++pos_;
        std::string v;
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == '"') {
                ++pos_;
                *out = v;
                return true;
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= s_.size()) return fail("JSON 转义不完整");
                const char e = s_[pos_];
                switch (e) {
                    case '"': v.push_back('"'); ++pos_; break;
                    case '\\': v.push_back('\\'); ++pos_; break;
                    case '/': v.push_back('/'); ++pos_; break;
                    case 'b': v.push_back('\b'); ++pos_; break;
                    case 'f': v.push_back('\f'); ++pos_; break;
                    case 'n': v.push_back('\n'); ++pos_; break;
                    case 'r': v.push_back('\r'); ++pos_; break;
                    case 't': v.push_back('\t'); ++pos_; break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!read_hex4(s_, pos_ + 1, &cp)) return fail("JSON \\u 错");
                        pos_ += 5;
                        // 代理对
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 1 < s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = 0;
                            if (read_hex4(s_, pos_ + 2, &lo) && lo >= 0xDC00 &&
                                lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) +
                                     (lo - 0xDC00);
                                pos_ += 6;
                            }
                        }
                        append_utf8(&v, cp);
                        break;
                    }
                    default: return fail("JSON 未知转义");
                }
                continue;
            }
            v.push_back(c);
            ++pos_;
        }
        return fail("JSON 字符串未闭合");
    }

    bool parse_number(Json* out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
        bool any = false;
        while (pos_ < s_.size() &&
               ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' ||
                s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' ||
                s_[pos_] == '-')) {
            ++pos_;
            any = true;
        }
        if (!any) return fail("JSON 期望数字");
        const std::string tok = s_.substr(start, pos_ - start);
        char* end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (end == nullptr || *end != '\0') return fail("JSON 数字非法");
        *out = Json::make_number(v);
        return true;
    }

    const std::string& s_;
    size_t pos_ = 0;
    std::string err_;
};

}  // namespace

Json Json::make_object() {
    Json j;
    j.type_ = Type::Object;
    return j;
}
Json Json::make_array() {
    Json j;
    j.type_ = Type::Array;
    return j;
}
Json Json::make_string(const std::string& s) {
    Json j;
    j.type_ = Type::String;
    j.str_ = s;
    return j;
}
Json Json::make_number(double v) {
    Json j;
    j.type_ = Type::Number;
    j.num_ = v;
    return j;
}
Json Json::make_bool(bool v) {
    Json j;
    j.type_ = Type::Bool;
    j.bool_ = v;
    return j;
}

double Json::as_number(double def) const {
    if (type_ == Type::Number) return num_;
    if (type_ == Type::Bool) return bool_ ? 1.0 : 0.0;
    if (type_ == Type::String) {
        char* end = nullptr;
        const double v = std::strtod(str_.c_str(), &end);
        if (end != nullptr && *end == '\0' && !str_.empty()) return v;
    }
    return def;
}

bool Json::as_bool(bool def) const {
    if (type_ == Type::Bool) return bool_;
    if (type_ == Type::Number) return num_ != 0.0;
    return def;
}

std::string Json::as_string(const std::string& def) const {
    if (type_ == Type::String) return str_;
    return def;
}

bool Json::has(const std::string& key) const {
    if (type_ != Type::Object) return false;
    for (const auto& kv : obj_) {
        if (kv.first == key) return true;
    }
    return false;
}

const Json& Json::operator[](const std::string& key) const {
    if (type_ == Type::Object) {
        for (const auto& kv : obj_) {
            if (kv.first == key) return kv.second;
        }
    }
    return null_json();
}

size_t Json::size() const noexcept {
    if (type_ == Type::Array) return arr_.size();
    if (type_ == Type::Object) return obj_.size();
    return 0;
}

const Json& Json::at(size_t i) const {
    if (type_ == Type::Array && i < arr_.size()) return arr_[i];
    return null_json();
}

void Json::set(const std::string& key, Json v) {
    if (type_ != Type::Object) {
        type_ = Type::Object;
        arr_.clear();
    }
    for (auto& kv : obj_) {
        if (kv.first == key) {
            kv.second = std::move(v);
            return;
        }
    }
    obj_.emplace_back(key, std::move(v));
}
void Json::set(const std::string& key, const std::string& v) {
    set(key, make_string(v));
}
void Json::set(const std::string& key, const char* v) {
    set(key, make_string(v == nullptr ? "" : std::string(v)));
}
void Json::set(const std::string& key, double v) { set(key, make_number(v)); }
void Json::set(const std::string& key, int64_t v) {
    set(key, make_number(static_cast<double>(v)));
}
void Json::set(const std::string& key, bool v) { set(key, make_bool(v)); }

void Json::push(Json v) {
    if (type_ != Type::Array) {
        type_ = Type::Array;
        obj_.clear();
    }
    arr_.push_back(std::move(v));
}

void Json::dump_to(std::string* out) const {
    switch (type_) {
        case Type::Null: out->append("null"); break;
        case Type::Bool: out->append(bool_ ? "true" : "false"); break;
        case Type::Number: {
            char buf[40];
            if (num_ == static_cast<double>(static_cast<int64_t>(num_)) &&
                std::fabs(num_) < 1e15) {
                std::snprintf(buf, sizeof(buf), "%lld",
                              static_cast<long long>(num_));
            } else {
                std::snprintf(buf, sizeof(buf), "%.10g", num_);
            }
            out->append(buf);
            break;
        }
        case Type::String:
            out->push_back('"');
            out->append(json_escape(str_));
            out->push_back('"');
            break;
        case Type::Array: {
            out->push_back('[');
            for (size_t i = 0; i < arr_.size(); ++i) {
                if (i != 0) out->push_back(',');
                arr_[i].dump_to(out);
            }
            out->push_back(']');
            break;
        }
        case Type::Object: {
            out->push_back('{');
            for (size_t i = 0; i < obj_.size(); ++i) {
                if (i != 0) out->push_back(',');
                out->push_back('"');
                out->append(json_escape(obj_[i].first));
                out->append("\":");
                obj_[i].second.dump_to(out);
            }
            out->push_back('}');
            break;
        }
    }
}

std::string Json::dump() const {
    std::string out;
    out.reserve(256);
    dump_to(&out);
    return out;
}

bool Json::parse(const std::string& text, Json* out, std::string* err) {
    Parser p(text);
    return p.run(out, err);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(c) & 0xFF);
                    out.append(buf);
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

bool json_unescape(const std::string& s, std::string* out) {
    Json j;
    std::string err;
    if (!Json::parse("\"" + s + "\"", &j, &err)) return false;
    *out = j.as_string();
    return true;
}

}  // namespace server
}  // namespace dsv41
