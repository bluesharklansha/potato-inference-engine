// pie_server.cpp -- Potato Inference Engine 的 OpenAI 兼容服务 + WebUI
//
// 用法：
//   pie_server <part1.gguf> [part2 ...] [--port 8080] [--host 127.0.0.1]
//              [--max-seq 2048] [--webui <目录>] [--model-id pie]
//
// 提供的接口（OpenAI 兼容）：
//   GET  /v1/models
//   POST /v1/chat/completions   （支持 stream=true 的 SSE 流式）
//   POST /v1/completions
//   GET  /health
//   GET  /v1/pie/stats           （引擎自己的速度统计，WebUI 用）
//   GET  /                      （WebUI）
//
// 环境变量沿用引擎那套：DSV41_GPUS / DSV41_RESIDENT_GPU / DSV41_STREAM_GPU ...

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "server/http_server.hpp"
#include "server/openai_routes.hpp"
#include "server/pie_service.hpp"

int main(int argc, char** argv) {
#ifdef _WIN32
    // 让控制台按 UTF-8 输出中文
    std::system("chcp 65001 >nul 2>&1");
#endif
    std::vector<std::string> shards;
    dsv41::server::ServerConfig cfg;
    int32_t max_seq = 2048;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) {
            cfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (a == "--host" && i + 1 < argc) {
            cfg.host = argv[++i];
        } else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::atoi(argv[++i]);
        } else if (a == "--webui" && i + 1 < argc) {
            cfg.webui_dir = argv[++i];
        } else if (a == "--model-id" && i + 1 < argc) {
            cfg.served_model_id = argv[++i];
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Potato Inference Engine (PIE) · OpenAI 兼容服务\n\n"
                "用法: %s <part1.gguf> [part2 ...] [选项]\n\n"
                "选项:\n"
                "  --port N        监听端口（默认 8080）\n"
                "  --host H        监听地址（默认 127.0.0.1；0.0.0.0 开放局域网）\n"
                "  --max-seq N     上下文长度（默认 2048）\n"
                "  --webui DIR     WebUI 静态资源目录（默认 webui）\n"
                "  --model-id ID   对外暴露的模型名（默认 pie）\n",
                argv[0]);
            return 0;
        } else if (a.rfind("--", 0) != 0) {
            shards.push_back(a);
        }
    }

    if (shards.empty()) {
        std::fprintf(stderr, "缺少模型分片路径。用 --help 看用法。\n");
        return 2;
    }

    std::printf("=== Potato Inference Engine (PIE) · 土豆推理引擎 ===\n\n");
    std::printf("[1/2] 加载模型（%zu 个分片，max_seq=%d）...\n", shards.size(),
                max_seq);

    dsv41::server::PieService svc;
    std::string err;
    if (!svc.load(shards, max_seq, &err)) {
        std::fprintf(stderr, "加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("      完成。vocab=%d  max_seq=%d  model_id=%s\n",
                svc.vocab_size(), svc.max_seq(), svc.model_id().c_str());

    std::printf("\n[2/2] 启动 HTTP 服务 %s:%u ...\n", cfg.host.c_str(),
                static_cast<unsigned>(cfg.port));

    dsv41::server::HttpServer srv;

    // 先把端口占住，拿到真实端口后再打印 URL —— 这里用一个小技巧：
    // run() 会阻塞，所以把 URL 打印放在第一次请求之前做不到。
    // 折中：port=0 时打印 will-bind 提示，实际端口由 srv.port() 在退出时给出。
    // 常用场景是显式传 --port，所以直接打印即可。
    std::printf("      WebUI:  http://%s:%u/\n", cfg.host.c_str(),
                static_cast<unsigned>(cfg.port));
    std::printf("      API:    http://%s:%u/v1/chat/completions\n",
                cfg.host.c_str(), static_cast<unsigned>(cfg.port));
    std::printf("      统计:   http://%s:%u/v1/pie/stats\n\n",
                cfg.host.c_str(), static_cast<unsigned>(cfg.port));
    std::printf("      Ctrl+C 停止\n\n");
    std::fflush(stdout);

    auto handler = dsv41::server::make_handler(&svc, cfg, shards);
    if (!srv.run(cfg.host, cfg.port, handler, &err)) {
        std::fprintf(stderr, "启动失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("\n服务已停止。\n");
    return 0;
}
