#include "server/pie_service.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace dsv41 {
namespace server {

size_t utf8_stable_len(const std::string& s) {
    if (s.empty()) return 0;
    // 从尾部回退，找最后一个 UTF-8 起始字节，判断它声明的长度是否够
    size_t i = s.size();
    size_t back = 0;
    while (i > 0 && back < 4) {
        --i;
        ++back;
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c & 0x80) == 0) return s.size();          // ASCII，稳
        if ((c & 0xC0) == 0xC0) {                      // 起始字节
            size_t need = 1;
            if ((c & 0xE0) == 0xC0) {
                need = 2;
            } else if ((c & 0xF0) == 0xE0) {
                need = 3;
            } else if ((c & 0xF8) == 0xF0) {
                need = 4;
            } else {
                return s.size();                       // 非法字节，原样放过
            }
            if (back >= need) return s.size();         // 完整
            return i;                                  // 不完整，截到起始字节前
        }
        // 0x80 续字节，继续回退
    }
    return s.size();
}

bool PieService::load(const std::vector<std::string>& shards, int32_t max_seq,
                      std::string* error) {
    if (shards.empty()) {
        if (error) *error = "没有给出模型分片路径";
        return false;
    }
    if (!loader_.open(shards, error)) return false;

    {
        std::string e;
        if (!tok_.build(loader_, &e)) {
            if (error) *error = "分词器: " + e;
            return false;
        }
    }

    ModelParams p;
    p.vocab_size = tok_.vocab_size();
    p.max_seq_len = max_seq > 0 ? max_seq : 512;
    p.kv_dtype = KvDtype::I8;

    // 设备列表必须由调用方填进 ModelParams —— 引擎自己**不读** DSV41_GPUS。
    // 漏了这一步的后果是整个模型跑在 CPU 上：日志会出现
    //   [SH-SLOW] layer=N 69 ms ptr=0/0/0
    // 每 token 上百秒。
    {
        const char* g = std::getenv("DSV41_GPUS");
        p.gpu_devices.clear();
        if (g != nullptr && g[0] != '\0' && std::string(g) != "none") {
            const std::string s2(g);
            size_t start = 0;
            while (start <= s2.size()) {
                const size_t comma = s2.find(',', start);
                const std::string tk =
                    s2.substr(start, comma == std::string::npos
                                         ? std::string::npos
                                         : comma - start);
                if (!tk.empty()) p.gpu_devices.push_back(std::atoi(tk.c_str()));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
    }
    if (const char* rmb = std::getenv("DSV41_RESIDENT_MB")) {
        p.expert_resident_bytes = std::atoll(rmb) << 20;
    }
    if (const char* zm = std::getenv("DSV41_ZONE_M")) {
        p.resident_zone_m = std::atoi(zm);
    }

    // ------------------------------------------------------------------
    // 存储层次报告
    //
    // 引擎的专家权重是 mmap 的，所以「从第几层读」由**文件放在哪里**决定：
    //   L4 本地 SSD  / L5 GGUF 文件 / L6 网络路径（UNC、SMB、HTTP 挂载）
    // L1 = VRAM（常驻池）、L2 = RAM（OS 页面缓存）由引擎自己管。
    //
    // 内存不足时不需要任何开关：OS 会把用过的专家页淘汰，
    // 下次 miss 时从下面这个层重新读 —— 慢，但不会崩。
    // ------------------------------------------------------------------
    {
        int64_t total_bytes = 0;
        int32_t n_net = 0;
        std::fprintf(stderr, "[TIER] 存储层次报告：\n");
        for (const auto& shard : shards) {
            const bool is_net = shard.rfind("\\\\", 0) == 0 ||
                                shard.rfind("//", 0) == 0 ||
                                shard.find("://") != std::string::npos;
            if (is_net) ++n_net;
            // 用 std::filesystem 取文件大小。
            // 不能用 fseek+ftell：Windows 上 long 是 32 位，
            // 36 GiB 的分片会溢出成负数（实测打印出 -0.00 GiB）。
            int64_t sz = 0;
            {
                std::error_code ec;
                const auto n = std::filesystem::file_size(shard, ec);
                if (!ec) sz = static_cast<int64_t>(n);
            }
            total_bytes += sz;
            std::fprintf(stderr, "[TIER]   %-6s %7.2f GiB  %s\n",
                         is_net ? "L6网络" : "L4磁盘",
                         static_cast<double>(sz) / 1073741824.0,
                         shard.c_str());
        }
        std::fprintf(stderr,
                     "[TIER]   合计 %.2f GiB（%d 个网络路径）\n"
                     "[TIER]   模型以 mmap 打开：专家权重按需读取，"
                     "L1=VRAM 常驻池，L2=OS 页面缓存，\n"
                     "[TIER]   缓存不足时自动回落到上面标注的层，性能下降但不中断\n",
                     static_cast<double>(total_bytes) / 1073741824.0, n_net);
    }

    if (p.gpu_devices.empty()) {
        std::fprintf(stderr,
                     "[WARN] DSV41_GPUS 未设置 -> 纯 CPU 推理，每 token 可能上百秒\n"
                     "       建议：set DSV41_GPUS=0,1\n");
    } else {
        std::fprintf(stderr, "[INFO] 使用 GPU:");
        for (int32_t d : p.gpu_devices) std::fprintf(stderr, " %d", d);
        std::fprintf(stderr, "\n");
    }

    if (!model_.load(loader_, p, error)) return false;

    logits_.assign(static_cast<size_t>(model_.params().vocab_size), 0.0f);
    prompt_ids_.clear();

    char buf[96];
    std::snprintf(buf, sizeof(buf), "pie-%d", model_.params().n_layers);
    model_id_ = buf;
    return true;
}

std::string PieService::build_prompt(
    const std::vector<ChatMessage>& messages) const {
    // 简洁的纯文本模板。
    //
    // 为什么不用 <|im_start|> 之类的特殊 token：这个引擎面向的是量化后的
    // 权重，词表里不一定有这些特殊 token（编码会退化成普通文本），
    // 硬用反而更差。纯文本 "role: content\n" 对 base/instruction 模型都够用。
    std::string out;
    out.reserve(256);
    for (const auto& m : messages) {
        out += m.role.empty() ? "user" : m.role;
        out += ": ";
        out += m.content;
        out += "\n";
    }
    out += "assistant: ";
    return out;
}

ChatResult PieService::chat(const std::vector<ChatMessage>& messages,
                            const ChatOptions& opt, const PieceFn& on_piece) {
    return complete(build_prompt(messages), opt, on_piece);
}

ChatResult PieService::complete(const std::string& prompt, const ChatOptions& opt,
                                const PieceFn& on_piece) {
    ChatResult r;
    std::vector<int32_t> ids = tok_.encode(prompt);
    if (ids.empty()) {
        ids.push_back(tok_.bos_id());
    }

    // 保留至少 1 个位置给生成
    const int32_t limit = model_.params().max_seq_len;
    if (static_cast<int32_t>(ids.size()) >= limit) {
        const size_t keep = static_cast<size_t>(limit - 1);
        ids.erase(ids.begin(), ids.end() - static_cast<long>(keep));
    }
    return run_tokens(ids, opt, on_piece);
}

ChatResult PieService::run_tokens(const std::vector<int32_t>& prompt_ids,
                                  const ChatOptions& opt, const PieceFn& on_piece) {
    ChatResult r;
    std::lock_guard<std::mutex> lk(mu_);

    const int32_t vocab = model_.params().vocab_size;
    const int32_t limit = model_.params().max_seq_len;
    if (logits_.size() != static_cast<size_t>(vocab)) {
        logits_.assign(static_cast<size_t>(vocab), 0.0f);
    }

    SampleConfig cfg;
    cfg.temperature = opt.temperature;
    cfg.top_p = opt.top_p;
    cfg.top_k = opt.top_k;
    cfg.repetition_penalty = opt.repetition_penalty;

    uint64_t seed = opt.seed;
    if (seed == 0) {
        seed = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    }
    Rng rng(seed);

    const auto t0 = std::chrono::steady_clock::now();

    // ---- prefill：逐 token 喂进 prompt，最后一个位置出 logits ----
    int32_t n_prompt = static_cast<int32_t>(prompt_ids.size());
    for (int32_t i = 0; i < n_prompt; ++i) {
        std::string e;
        if (!model_.forward_token(prompt_ids[static_cast<size_t>(i)], i,
                                  logits_.data(), &e)) {
            r.error = "prefill 失败: " + e;
            return r;
        }
    }
    r.n_prompt = n_prompt;

    // ---- decode ----
    std::vector<int32_t> recent;
    recent.reserve(64);
    // emitted 先置成 prompt 的文本：否则第一次 decode(prompt+gen) 会把整个
    // prompt 当成“新增内容”回显给用户（实测确实会）。
    std::string emitted = tok_.decode(prompt_ids);
    std::string produced;     // 已生成的全部文本（用于 stop 判定）
    std::vector<int32_t> all_ids = prompt_ids;

    int32_t pos = n_prompt;
    const int32_t cap = std::max(1, std::min(opt.max_tokens, limit - pos));
    int32_t generated = 0;
    bool aborted = false;

    while (generated < cap && pos < limit) {
        const int32_t next = sample(logits_.data(), vocab, cfg, rng,
                                    recent.empty() ? nullptr : recent.data(),
                                    static_cast<int32_t>(recent.size()));
        recent.push_back(next);
        if (recent.size() > 32) recent.erase(recent.begin());
        all_ids.push_back(next);
        ++generated;

        // 增量解码：整体 decode 后只取新增的稳定前缀
        std::string full = tok_.decode(all_ids);
        const size_t stable = utf8_stable_len(full);
        if (stable > emitted.size()) {
            const std::string delta = full.substr(emitted.size(),
                                                  stable - emitted.size());
            emitted.assign(full, 0, stable);
            produced += delta;
            if (on_piece && !delta.empty()) {
                if (!on_piece(delta)) {
                    aborted = true;
                    r.finish_reason = "stop";
                    break;
                }
            }
        }

        // stop 序列
        bool hit_stop = false;
        for (const auto& s : opt.stop) {
            if (!s.empty() && produced.size() >= s.size() &&
                produced.compare(produced.size() - s.size(), s.size(), s) == 0) {
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) {
            r.finish_reason = "stop";
            break;
        }
        if (next == tok_.eos_id()) {
            r.finish_reason = "stop";
            break;
        }
        if (pos + 1 >= limit) {
            r.finish_reason = "length";
            break;
        }

        std::string e;
        if (!model_.forward_token(next, pos, logits_.data(), &e)) {
            r.error = "decode 失败: " + e;
            r.n_generated = generated;
            return r;
        }
        ++pos;
    }

    const auto t1 = std::chrono::steady_clock::now();
    r.seconds = std::chrono::duration<double>(t1 - t0).count();
    r.n_generated = generated;
    r.text = produced;
    if (r.finish_reason.empty() || (generated >= cap && !aborted)) {
        if (generated >= cap) r.finish_reason = "length";
    }
    r.ok = r.error.empty();
    return r;
}

}  // namespace server
}  // namespace dsv41
