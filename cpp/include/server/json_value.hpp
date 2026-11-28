#pragma once

// 极简 JSON —— 只为本项目的 HTTP 服务用，不追求完整实现。
//
// 为什么不引入第三方库：这个项目的构建链刻意保持零外部依赖
// （cmake + MSVC + CUDA 而已），一个 200 行的 JSON 比拉一个包更可控。

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dsv41 {
namespace server {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    static Json make_object();
    static Json make_array();
    static Json make_string(const std::string& s);
    static Json make_number(double v);
    static Json make_bool(bool v);

    [[nodiscard]] Type type() const noexcept { return type_; }
    [[nodiscard]] bool is_null() const noexcept { return type_ == Type::Null; }
    [[nodiscard]] bool is_object() const noexcept { return type_ == Type::Object; }
    [[nodiscard]] bool is_array() const noexcept { return type_ == Type::Array; }
    [[nodiscard]] bool is_string() const noexcept { return type_ == Type::String; }
    [[nodiscard]] bool is_number() const noexcept { return type_ == Type::Number; }

    /// 取标量值（类型不符时返回默认值，方便服务端宽容处理请求）
    [[nodiscard]] double as_number(double def = 0.0) const;
    [[nodiscard]] bool as_bool(bool def = false) const;
    [[nodiscard]] std::string as_string(const std::string& def = "") const;

    /// 对象成员访问；不存在或不是对象时返回静态 null
    [[nodiscard]] bool has(const std::string& key) const;
    [[nodiscard]] const Json& operator[](const std::string& key) const;

    /// 数组访问
    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] const Json& at(size_t i) const;

    // 构造
    void set(const std::string& key, Json v);
    void set(const std::string& key, const std::string& v);
    void set(const std::string& key, const char* v);
    void set(const std::string& key, double v);
    void set(const std::string& key, int64_t v);
    void set(const std::string& key, bool v);
    void push(Json v);

    /// 序列化（不带缩进）
    [[nodiscard]] std::string dump() const;

    /// 解析；失败时返回 false 并填 err
    static bool parse(const std::string& text, Json* out, std::string* err);

private:
    void dump_to(std::string* out) const;

    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;
};

/// JSON 字符串转义/反转义
std::string json_escape(const std::string& s);
bool json_unescape(const std::string& s, std::string* out);

}  // namespace server
}  // namespace dsv41
