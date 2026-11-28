#pragma once

// OpenAI 兼容路由 + WebUI 静态资源

#include <cstdint>
#include <string>

#include "server/http_server.hpp"
#include "server/pie_service.hpp"

namespace dsv41 {
namespace server {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string webui_dir = "webui";
    std::string served_model_id = "pie";
};

/// 生成 HTTP 处理器（内部持有 PieService 引用，需保证生命周期）
HttpServer::Handler make_handler(PieService* svc, const ServerConfig& cfg,
                                 const std::vector<std::string>& shard_paths);

}  // namespace server
}  // namespace dsv41
