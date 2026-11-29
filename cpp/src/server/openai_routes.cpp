#include "server/openai_routes.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

#include "server/json_value.hpp"

namespace dsv41 {
namespace server {

namespace {

const char* kJson = "application/json; charset=utf-8";
const char* kSse = "text/event-stream; charset=utf-8";

/// OpenAI 风格的错误体：{"error":{"message":..., "type":..., "code":...}}
/// 所有错误路径统一走这里 —— 客户端（openai-python / LangChain / Cherry Studio）
/// 都按这个结构解析错误，返回纯文本会让它们报"解析失败"而不是显示真正原因。
Json error_body(const std::string& message, const char* type, int code) {
    Json root = Json::make_object();
    Json err = Json::make_object();
    err.set("message", message);
    err.set("type", type);
    err.set("code", static_cast<int64_t>(code));
    root.set("error", err);
    return root;
}

int64_t now_epoch() {
    return static_cast<int64_t>(std::time(nullptr));
}

std::string new_id(const char* prefix) {
    static std::mutex mu;
    static int64_t seq = 0;
    std::lock_guard<std::mutex> lk(mu);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%lld", prefix,
                  static_cast<long long>(now_epoch()),
                  static_cast<long long>(++seq));
    return buf;
}

ChatOptions parse_options(const Json& body) {
    ChatOptions o;
    if (body.has("temperature")) {
        o.temperature = static_cast<float>(body["temperature"].as_number(0.7));
    }
    if (body.has("top_p")) {
        o.top_p = static_cast<float>(body["top_p"].as_number(0.9));
    }
    if (body.has("top_k")) {
        o.top_k = static_cast<int32_t>(body["top_k"].as_number(0));
    }
    if (body.has("repetition_penalty")) {
        o.repetition_penalty =
            static_cast<float>(body["repetition_penalty"].as_number(1.1));
    }
    if (body.has("max_tokens")) {
        o.max_tokens = static_cast<int32_t>(body["max_tokens"].as_number(256));
    } else if (body.has("max_completion_tokens")) {
        o.max_tokens =
            static_cast<int32_t>(body["max_completion_tokens"].as_number(256));
    }
    if (body.has("seed")) {
        o.seed = static_cast<uint64_t>(body["seed"].as_number(0));
    }
    if (body.has("stop")) {
        const Json& st = body["stop"];
        if (st.is_string()) {
            o.stop.push_back(st.as_string());
        } else if (st.is_array()) {
            for (size_t i = 0; i < st.size(); ++i) {
                const std::string s = st.at(i).as_string();
                if (!s.empty()) o.stop.push_back(s);
            }
        }
    }
    // 纯文本对话模板下，模型会自然地续写下一轮 "user: / assistant:"。
    // 默认把它们当停止词，回复才不会拖着下一轮对话一起生成。
    if (o.stop.empty()) {
        o.stop.push_back("\nuser:");
        o.stop.push_back("\nassistant:");
        o.stop.push_back("\nUser:");
        o.stop.push_back("\nAssistant:");
    }
    if (o.max_tokens < 1) o.max_tokens = 1;
    if (o.max_tokens > 8192) o.max_tokens = 8192;
    if (o.temperature < 0.0f) o.temperature = 0.0f;
    if (o.top_p <= 0.0f || o.top_p > 1.0f) o.top_p = 1.0f;
    return o;
}

std::vector<ChatMessage> parse_messages(const Json& body, std::string* err) {
    std::vector<ChatMessage> out;
    const Json& msgs = body["messages"];
    if (!msgs.is_array() || msgs.size() == 0) {
        if (err) *err = "messages 必须是非空数组";
        return out;
    }
    for (size_t i = 0; i < msgs.size(); ++i) {
        const Json& m = msgs.at(i);
        ChatMessage cm;
        cm.role = m["role"].as_string("user");
        const Json& c = m["content"];
        if (c.is_string()) {
            cm.content = c.as_string();
        } else if (c.is_array()) {
            // 兼容多段 content（OpenAI 的 [{type:"text",text:"..."}] 形式）
            for (size_t k = 0; k < c.size(); ++k) {
                const Json& part = c.at(k);
                if (part.is_object() && part.has("text")) {
                    cm.content += part["text"].as_string();
                }
            }
        }
        out.push_back(std::move(cm));
    }
    return out;
}

// 一次请求的统计，供 WebUI 显示速度
struct LastStats {
    std::mutex mu;
    int32_t n_prompt = 0;
    int32_t n_generated = 0;
    double seconds = 0.0;
    std::string finish_reason;
};
LastStats& stats() {
    static LastStats s;
    return s;
}

void handle_models(const ServerConfig& cfg, HttpConnection& conn) {
    Json root = Json::make_object();
    root.set("object", "list");
    Json data = Json::make_array();
    Json m = Json::make_object();
    m.set("id", cfg.served_model_id);
    m.set("object", "model");
    m.set("created", now_epoch());
    m.set("owned_by", "local");
    data.push(m);
    root.set("data", data);
    conn.send(200, kJson, root.dump());
}

void handle_stats(PieService* svc, HttpConnection& conn) {
    Json root = Json::make_object();
    root.set("object", "pie.stats");
    LastStats& s = stats();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        root.set("prompt_tokens", static_cast<int64_t>(s.n_prompt));
        root.set("completion_tokens", static_cast<int64_t>(s.n_generated));
        root.set("seconds", s.seconds);
        if (s.seconds > 0.0 && s.n_generated > 0) {
            root.set("tokens_per_second",
                     static_cast<double>(s.n_generated) / s.seconds);
            root.set("seconds_per_token", s.seconds /
                                              static_cast<double>(s.n_generated));
        } else {
            root.set("tokens_per_second", 0.0);
            root.set("seconds_per_token", 0.0);
        }
        root.set("finish_reason", s.finish_reason);
    }
    root.set("forwards", static_cast<int64_t>(svc->forwards()));
    root.set("engine_seconds", svc->elapsed_seconds());
    root.set("max_seq", static_cast<int64_t>(svc->max_seq()));
    root.set("vocab_size", static_cast<int64_t>(svc->vocab_size()));
    root.set("model", svc->model_id());
    conn.send(200, kJson, root.dump());
}

void handle_chat(PieService* svc, const ServerConfig& cfg, const HttpRequest& req,
                 HttpConnection& conn) {
    Json body;
    std::string jerr;
    if (!Json::parse(req.body, &body, &jerr)) {
        conn.send(400, kJson,
                  error_body(std::string("请求体不是合法 JSON: ") + jerr,
                             "invalid_request_error", 400).dump());
        return;
    }

    std::string merr;
    std::vector<ChatMessage> messages = parse_messages(body, &merr);
    if (messages.empty()) {
        conn.send(400, kJson,
                  error_body(merr, "invalid_request_error", 400).dump());
        return;
    }

    const ChatOptions opt = parse_options(body);
    const bool stream = body["stream"].as_bool(false);
    const std::string id = new_id("chatcmpl");
    const int64_t created = now_epoch();

    if (!stream) {
        ChatResult r = svc->chat(messages, opt, nullptr);
        {
            LastStats& s = stats();
            std::lock_guard<std::mutex> lk(s.mu);
            s.n_prompt = r.n_prompt;
            s.n_generated = r.n_generated;
            s.seconds = r.seconds;
            s.finish_reason = r.finish_reason;
        }
        if (!r.ok) {
            conn.send(500, kJson, error_body(r.error, "server_error", 500).dump());
            return;
        }
        Json root = Json::make_object();
        root.set("id", id);
        root.set("object", "chat.completion");
        root.set("created", created);
        root.set("model", cfg.served_model_id);
        Json choices = Json::make_array();
        Json t = Json::make_object();
        t.set("index", static_cast<int64_t>(0));
        Json msg = Json::make_object();
        msg.set("role", "assistant");
        msg.set("content", r.text);
        t.set("message", msg);
        t.set("finish_reason", r.finish_reason);
        choices.push(t);
        root.set("choices", choices);
        Json usage = Json::make_object();
        usage.set("prompt_tokens", static_cast<int64_t>(r.n_prompt));
        usage.set("completion_tokens", static_cast<int64_t>(r.n_generated));
        usage.set("total_tokens",
                  static_cast<int64_t>(r.n_prompt + r.n_generated));
        root.set("usage", usage);
        conn.send(200, kJson, root.dump());
        return;
    }

    // ---- 流式 ----
    conn.begin_stream(kSse);
    auto send_chunk = [&](const std::string& delta, const char* finish,
                          const char* role = nullptr) -> bool {
        Json root = Json::make_object();
        root.set("id", id);
        root.set("object", "chat.completion.chunk");
        root.set("created", created);
        root.set("model", cfg.served_model_id);
        Json choices = Json::make_array();
        Json t = Json::make_object();
        t.set("index", static_cast<int64_t>(0));
        Json d = Json::make_object();
        // OpenAI 的第一个 chunk 带 {"role":"assistant"}，有些客户端靠它初始化消息。
        if (role != nullptr) d.set("role", role);
        if (!delta.empty()) d.set("content", delta);
        t.set("delta", d);
        t.set("finish_reason", finish == nullptr ? Json() : Json::make_string(finish));
        choices.push(t);
        root.set("choices", choices);
        const std::string line = "data: " + root.dump() + "\n\n";
        return conn.write(line);
    };

    if (!send_chunk(std::string(), nullptr, "assistant")) {
        conn.end_stream();
        return;
    }

    ChatResult r = svc->chat(messages, opt, [&](const std::string& piece) {
        return send_chunk(piece, nullptr);
    });
    {
        LastStats& s = stats();
        std::lock_guard<std::mutex> lk(s.mu);
        s.n_prompt = r.n_prompt;
        s.n_generated = r.n_generated;
        s.seconds = r.seconds;
        s.finish_reason = r.finish_reason;
    }
    if (r.ok) {
        send_chunk(std::string(), r.finish_reason.c_str());
    } else {
        Json e = Json::make_object();
        Json err = Json::make_object();
        err.set("message", r.error);
        e.set("error", err);
        conn.write("data: " + e.dump() + "\n\n");
    }
    conn.write("data: [DONE]\n\n");
    conn.end_stream();
}

void handle_completions(PieService* svc, const ServerConfig& cfg,
                        const HttpRequest& req, HttpConnection& conn) {
    Json body;
    std::string jerr;
    if (!Json::parse(req.body, &body, &jerr)) {
        conn.send(400, kJson,
                  error_body(std::string("请求体不是合法 JSON: ") + jerr,
                             "invalid_request_error", 400).dump());
        return;
    }
    // 本版本没有实现 /v1/completions 的 SSE 流式；与其静默返回非流式结果，
    // 不如明确报错让调用方改用 chat/completions 或不带 stream。
    if (body["stream"].as_bool(false)) {
        conn.send(400, kJson,
                  error_body("/v1/completions 暂不支持 stream=true；"
                             "请改用 /v1/chat/completions（支持 SSE），"
                             "或不带 stream 调用本接口。",
                             "invalid_request_error", 400).dump());
        return;
    }
    const std::string prompt = body["prompt"].as_string();
    const ChatOptions opt = parse_options(body);

    std::string text;
    ChatResult r = svc->complete(prompt, opt,
                                 [&](const std::string& p) {
                                     text += p;
                                     return true;
                                 });
    if (!r.ok) {
        conn.send(500, kJson, error_body(r.error, "server_error", 500).dump());
        return;
    }
    Json root = Json::make_object();
    root.set("id", new_id("cmpl"));
    root.set("object", "text_completion");
    root.set("created", now_epoch());
    root.set("model", cfg.served_model_id);
    Json choices = Json::make_array();
    Json t = Json::make_object();
    t.set("index", static_cast<int64_t>(0));
    t.set("text", text);
    t.set("finish_reason", r.finish_reason);
    choices.push(t);
    root.set("choices", choices);
    Json usage = Json::make_object();
    usage.set("prompt_tokens", static_cast<int64_t>(r.n_prompt));
    usage.set("completion_tokens", static_cast<int64_t>(r.n_generated));
    usage.set("total_tokens",
              static_cast<int64_t>(r.n_prompt + r.n_generated));
    root.set("usage", usage);
    conn.send(200, kJson, root.dump());
}

}  // namespace

HttpServer::Handler make_handler(PieService* svc, const ServerConfig& cfg,
                                 const std::vector<std::string>& shard_paths) {
    (void)shard_paths;
    return [svc, cfg](const HttpRequest& req, HttpConnection& conn) {
        const std::string& path = req.path;

        if (path == "/health" || path == "/v1/health") {
            Json root = Json::make_object();
            root.set("status", svc->ready() ? "ok" : "loading");
            conn.send(200, kJson, root.dump());
            return;
        }
        if (path.rfind("/v1/models/", 0) == 0) {
            // GET /v1/models/{id}：部分客户端（含 openai-python 的 models.retrieve）
            // 会单独取一个模型。
            const std::string want = path.substr(std::string("/v1/models/").size());
            if (want == cfg.served_model_id) {
                Json m = Json::make_object();
                m.set("id", cfg.served_model_id);
                m.set("object", "model");
                m.set("created", now_epoch());
                m.set("owned_by", "local");
                conn.send(200, kJson, m.dump());
            } else {
                conn.send(404, kJson,
                          error_body("模型不存在: " + want, "invalid_request_error", 404).dump());
            }
            return;
        }
        if (path.rfind("/v1/models", 0) == 0) {
            handle_models(cfg, conn);
            return;
        }
        if (path == "/v1/pie/stats") {
            handle_stats(svc, conn);
            return;
        }
        if (path == "/v1/chat/completions") {
            if (req.method != "POST") {
                conn.send(405, kJson,
                          error_body("只支持 POST", "invalid_request_error", 405).dump());
                return;
            }
            handle_chat(svc, cfg, req, conn);
            return;
        }
        if (path == "/v1/completions") {
            if (req.method != "POST") {
                conn.send(405, kJson,
                          error_body("只支持 POST", "invalid_request_error", 405).dump());
                return;
            }
            handle_completions(svc, cfg, req, conn);
            return;
        }

        // ---- WebUI 静态资源 ----
        std::string rel;
        if (path == "/" || path == "/index.html") {
            rel = "index.html";
        } else if (path == "/app.js") {
            rel = "app.js";
        } else if (path == "/style.css") {
            rel = "style.css";
        } else if (path == "/favicon.ico") {
            conn.send(204, nullptr, "");
            return;
        } else {
            conn.send_text(404, "未知路由: " + path);
            return;
        }
        const char* ctype = "text/html; charset=utf-8";
        if (rel == "app.js") ctype = "application/javascript; charset=utf-8";
        if (rel == "style.css") ctype = "text/css; charset=utf-8";
        const std::string full = cfg.webui_dir + "/" + rel;
        conn.send_file(200, ctype, full);
    };
}

}  // namespace server
}  // namespace dsv41
