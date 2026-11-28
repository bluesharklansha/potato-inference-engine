#include "server/http_server.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace dsv41 {
namespace server {

namespace {

#ifdef _WIN32
using sock_t = SOCKET;
constexpr sock_t kInvalid = INVALID_SOCKET;
void close_sock(sock_t s) { ::closesocket(s); }
#else
using sock_t = int;
constexpr sock_t kInvalid = -1;
void close_sock(sock_t s) { ::close(s); }
#endif

std::string lower(std::string s) {
    for (auto& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

constexpr size_t kMaxHeader = 64 * 1024;
constexpr size_t kMaxBody = 32 * 1024 * 1024;

}  // namespace

// ---------------------------------------------------------------- HttpRequest

std::string HttpRequest::header(const std::string& name) const {
    const std::string want = lower(name);
    for (const auto& kv : headers) {
        if (lower(kv.first) == want) return kv.second;
    }
    return {};
}

// ------------------------------------------------------------- HttpConnection

bool HttpConnection::raw_send(const char* data, size_t len) {
    if (aborted_) return false;
    sock_t s = static_cast<sock_t>(reinterpret_cast<uintptr_t>(sock_));
    size_t off = 0;
    while (off < len) {
        const int n = ::send(s, data + off, static_cast<int>(len - off), 0);
        if (n <= 0) {
            aborted_ = true;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

void HttpConnection::send_headers(int status, const char* content_type,
                                  size_t content_length, bool chunked) {
    if (sent_header_) return;
    sent_header_ = true;
    std::string h;
    h.reserve(256);
    h += "HTTP/1.1 ";
    h += std::to_string(status);
    h += " ";
    h += status_text(status);
    h += "\r\n";
    if (content_type != nullptr && content_type[0] != '\0') {
        h += "Content-Type: ";
        h += content_type;
        h += "\r\n";
    }
    if (chunked) {
        h += "Transfer-Encoding: chunked\r\n";
    } else {
        h += "Content-Length: ";
        h += std::to_string(content_length);
        h += "\r\n";
    }
    h += "Cache-Control: no-store\r\n";
    h += "Access-Control-Allow-Origin: *\r\n";
    h += "Access-Control-Allow-Headers: *\r\n";
    h += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    h += keep_alive_ ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    h += "\r\n";
    raw_send(h.data(), h.size());
}

void HttpConnection::send(int status, const char* content_type,
                          const std::string& body) {
    send_headers(status, content_type, body.size(), false);
    if (!body.empty()) raw_send(body.data(), body.size());
}

void HttpConnection::send_text(int status, const std::string& text) {
    send(status, "text/plain; charset=utf-8", text);
}

void HttpConnection::send_file(int status, const char* content_type,
                               const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        send_text(404, "文件不存在: " + path);
        return;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string body = ss.str();
    send(status, content_type, body);
}

void HttpConnection::begin_stream(const char* content_type) {
    streaming_ = true;
    send_headers(200, content_type, 0, true);
}

bool HttpConnection::write(const std::string& chunk) {
    if (!streaming_ || aborted_) return false;
    if (chunk.empty()) return true;
    char head[32];
    const int n = std::snprintf(head, sizeof(head), "%zx\r\n", chunk.size());
    if (!raw_send(head, static_cast<size_t>(n))) return false;
    if (!raw_send(chunk.data(), chunk.size())) return false;
    return raw_send("\r\n", 2);
}

void HttpConnection::end_stream() {
    if (!streaming_) return;
    raw_send("0\r\n\r\n", 5);
    streaming_ = false;
}

// ---------------------------------------------------------------- HttpServer

HttpServer::~HttpServer() {
    stop();
#ifdef _WIN32
    WSACleanup();
#endif
}

void HttpServer::stop() {
    stopping_ = true;
    if (listen_ != ~static_cast<uintptr_t>(0)) {
        sock_t s = static_cast<sock_t>(listen_);
        close_sock(s);
        listen_ = ~static_cast<uintptr_t>(0);
    }
}

bool HttpServer::run(const std::string& host, uint16_t port, Handler handler,
                     std::string* error) {
    handler_ = std::move(handler);

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        if (error) *error = "WSAStartup 失败";
        return false;
    }
#endif

    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalid) {
        if (error) *error = "socket() 失败";
        return false;
    }
    int yes = 1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR,
                 reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (error) *error = "bind 失败（端口被占用？）";
        close_sock(s);
        return false;
    }
    if (::listen(s, 16) != 0) {
        if (error) *error = "listen 失败";
        close_sock(s);
        return false;
    }

    sockaddr_in bound{};
#ifdef _WIN32
    int blen = sizeof(bound);
#else
    socklen_t blen = sizeof(bound);
#endif
    if (::getsockname(s, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        port_ = ntohs(bound.sin_port);
    } else {
        port_ = port;
    }
    listen_ = static_cast<uintptr_t>(s);

    while (!stopping_) {
        sockaddr_in peer{};
#ifdef _WIN32
        int plen = sizeof(peer);
#else
        socklen_t plen = sizeof(peer);
#endif
        const sock_t c =
            ::accept(s, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (c == kInvalid) {
            if (stopping_) break;
            continue;
        }
        handle_one(reinterpret_cast<void*>(static_cast<uintptr_t>(c)));
        close_sock(c);
    }
    return true;
}

void HttpServer::handle_one(void* client) {
    const sock_t c = static_cast<sock_t>(reinterpret_cast<uintptr_t>(client));

    // 收头部
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const int n = ::recv(c, tmp, sizeof(tmp), 0);
        if (n <= 0) return;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > kMaxHeader && header_end == std::string::npos) {
            HttpConnection conn(client, false);
            conn.send_text(413, "请求头过大");
            return;
        }
    }

    HttpRequest req;
    {
        std::istringstream ls(buf.substr(0, header_end));
        std::string line;
        if (!std::getline(ls, line)) return;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        {
            std::istringstream rs(line);
            std::string target, ver;
            rs >> req.method >> target >> ver;
            const size_t q = target.find('?');
            if (q == std::string::npos) {
                req.path = target;
            } else {
                req.path = target.substr(0, q);
                req.query = target.substr(q + 1);
            }
        }
        while (std::getline(ls, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) break;
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            std::string v = line.substr(colon + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) {
                v.erase(v.begin());
            }
            req.headers.emplace_back(std::move(k), std::move(v));
        }
    }

    // 收 body
    size_t content_length = 0;
    {
        const std::string cl = req.header("content-length");
        if (!cl.empty()) content_length = static_cast<size_t>(std::stoull(cl));
    }
    if (content_length > kMaxBody) {
        HttpConnection conn(client, false);
        conn.send_text(413, "请求体过大");
        return;
    }
    req.body = buf.substr(header_end + 4);
    while (req.body.size() < content_length) {
        const int n = ::recv(c, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) req.body.resize(content_length);

    const bool keep_alive =
        lower(req.header("connection")).find("keep-alive") != std::string::npos;
    HttpConnection conn(client, keep_alive);

    if (req.method == "OPTIONS") {
        conn.send(204, nullptr, "");
        return;
    }

    if (!handler_) {
        conn.send_text(500, "服务未就绪");
        return;
    }
    handler_(req, conn);
}

}  // namespace server
}  // namespace dsv41
