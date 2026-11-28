#pragma once

// 极简 HTTP/1.1 服务 —— 只为本项目的 OpenAI 兼容接口和 WebUI 服务。
//
// 设计取舍：
//   * Windows 上直接用 Winsock2，不引入 httplib/crow 之类的依赖
//   * 每个连接一个线程（本地单人使用，不需要高并发）
//   * 默认 Connection: close，一次请求一个连接 —— 少一类状态机 bug
//   * 支持 chunked 流式输出（SSE 需要）

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace dsv41 {
namespace server {

struct HttpRequest {
    std::string method;
    std::string path;    // 不含 query
    std::string query;   // ? 之后的部分（不含 ?）
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    /// 大小写不敏感的头部读取
    [[nodiscard]] std::string header(const std::string& name) const;
};

class HttpConnection {
public:
    /// 一次性响应
    void send(int status, const char* content_type, const std::string& body);
    /// 直接回一个文件（WebUI 静态资源）
    void send_file(int status, const char* content_type, const std::string& path);
    /// 404 / 文本错误
    void send_text(int status, const std::string& text);

    /// 流式：先发 200 + Transfer-Encoding: chunked，再逐块写
    void begin_stream(const char* content_type);
    /// 写一块；返回 false 表示客户端断开（调用方应停止生成）
    bool write(const std::string& chunk);
    void end_stream();

    [[nodiscard]] bool aborted() const noexcept { return aborted_; }

private:
    friend class HttpServer;
    HttpConnection(void* sock, bool keep_alive) : sock_(sock), keep_alive_(keep_alive) {}

    bool raw_send(const char* data, size_t len);
    void send_headers(int status, const char* content_type, size_t content_length,
                      bool chunked);

    void* sock_ = nullptr;
    bool keep_alive_ = false;
    bool streaming_ = false;
    bool sent_header_ = false;
    bool aborted_ = false;
};

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, HttpConnection&)>;

    ~HttpServer();

    /// 启动并阻塞在 accept 循环里。port=0 时由系统分配（可从 port() 取回）。
    bool run(const std::string& host, uint16_t port, Handler handler,
             std::string* error);

    /// 从另一个线程请求停止
    void stop();

    [[nodiscard]] uint16_t port() const noexcept { return port_; }

private:
    void handle_one(void* client);

    uintptr_t listen_ = ~static_cast<uintptr_t>(0);
    uint16_t port_ = 0;
    bool stopping_ = false;
    Handler handler_;
};

}  // namespace server
}  // namespace dsv41
