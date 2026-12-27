// ============================================================================
// test_e2e.cpp -- 端到端：真实 GGUF 出 token
//
// 用法：dsv41_e2e_test <part1> <part2> [part3 ...] [--tokens N] [--gen N]
//
// 这是最慢的测试：每层 6 个路由专家 + 1 个共享专家，40 层，
// CPU 逐行反量化。单 token 预计数秒到数十秒。
// ============================================================================
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool all_finite(const float* v, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

/// 取 logits 的 top-k
std::vector<std::pair<float, int32_t>> topk(const float* logits, int32_t n,
                                            int32_t k) {
    std::vector<int32_t> idx(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) {
                          return logits[a] > logits[b];
                      });
    std::vector<std::pair<float, int32_t>> out;
    for (int32_t i = 0; i < k; ++i) {
        out.emplace_back(logits[idx[static_cast<size_t>(i)]],
                         idx[static_cast<size_t>(i)]);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    int32_t n_gen = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gen" && i + 1 < argc) {
            n_gen = std::atoi(argv[++i]);
        } else {
            shards.push_back(a);
        }
    }
    if (shards.empty()) {
        std::printf("用法: %s <part1.gguf> [part2 ...] [--gen N]\n", argv[0]);
        return 2;
    }

    std::printf("=== 端到端推理测试 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("分片 %d  张量 %d\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    // ---- tokenizer ----
    Tokenizer tok;
    check(tok.build(loader, &err), "tokenizer 构建: " + err);
    if (!tok.ready()) {
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }
    std::printf("vocab %d\n\n", tok.vocab_size());

    // ---- 模型 ----
    ModelParams p;
    p.vocab_size = tok.vocab_size();
    // 默认 64 只够冒烟测试。做双引擎比对需要更长序列，
    // 用 DSV41_MAX_SEQ 覆盖（index_k_table / compress KV 会按它预分配）。
    p.max_seq_len = 64;
    if (const char* ms = std::getenv("DSV41_MAX_SEQ")) {
        const int v = std::atoi(ms);
        if (v > 0) p.max_seq_len = v;
    }
    p.kv_dtype = KvDtype::I8;

    // 启用 GPU：注意力+共享专家常驻，路由专家流式。
    // 不开的话这套 40 层要 110 秒/token（纯 CPU 逐行反量化）。
    //
    // 设备列表从 DSV41_GPUS 读，与 diag_profile 等工具保持一致：
    //   空或 "none" -> 纯 CPU
    //   "0"        -> 单卡
    //   "0,1"      -> 双卡
    {
        const char* g = std::getenv("DSV41_GPUS");
        p.gpu_devices.clear();
        if (g != nullptr && g[0] != '\0' &&
            std::string(g) != "none") {
            std::string s2(g);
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
    // 池 / 三区 / 角色锁定，同样从环境变量读
    if (const char* rmb = std::getenv("DSV41_RESIDENT_MB")) {
        p.expert_resident_bytes = (std::atoll(rmb) << 20);
    }
    if (const char* zm = std::getenv("DSV41_ZONE_M")) {
        p.resident_zone_m = std::atoi(zm);
    }
    if (const char* rg = std::getenv("DSV41_RESIDENT_GPU")) {
        p.resident_on_high_bw = false;
    }
    // 流式专家是否拆到多卡（每卡一个 ExpertStream）。
    // 卡0 已解锁 PCIe 3.0 x16（实测 ~5.6 GB/s），卡1 x8（~2.8 GB/s）。
    // 关掉后流式专家只走 gpu_devices[0]，用来测「卡2 加/不加入流式专家」。
    if (const char* sp = std::getenv("DSV41_EXPERT_SPLIT")) {
        p.expert_split_across_gpus = (std::atoi(sp) != 0);
    }
    // RAM 预热：DSV41_WARM_UP=1 时在 load 末尾把全部张量读进系统文件缓存
    if (const char* wu = std::getenv("DSV41_WARM_UP")) {
        p.warm_up_ram = (std::atoi(wu) != 0);
        p.warm_up_verbose = true;
    }
    // Engram 表缓存预算。
    //
    // 默认 1 GiB（约 745 万行 LRU）。这个默认值经过实测：
    //   1 GiB 表 + 权重预热 199 GiB  -> 0.63 s/token
    //   100 GiB 表（97.1% 常驻）+ 不预热权重 -> 3.0 s/token  ← 更慢
    // 原因：engram 每 token 只花约 23 ms，而专家权重（138.8 GiB）是真正的
    // 热点。把 RAM 让给表会把权重挤出内存，每层重新读盘。
    // 所以默认保持小预算，想实验用 DSV41_ENGRAM_CACHE_GIB=N 覆盖。
    p.engram_cache_bytes = 1LL << 30;
    if (const char* eg = std::getenv("DSV41_ENGRAM_CACHE_GIB")) {
        const double g = std::atof(eg);
        if (g > 0.0) {
            p.engram_cache_bytes = static_cast<int64_t>(g * 1073741824.0);
        }
    }
    std::printf("GPU 设备: %zu 个\n", p.gpu_devices.size());

    // 必须显式设置 Block 参数：
    // ModelParams::block 的默认值是给单元测试用的小模型，
    // 真实模型的 head_dim/o_groups 等必须与权重一致，否则形状检查会失败或越界。
    p.block.dim = 5120;
    p.block.hc_mult = 4;
    p.block.attn.n_heads = 64;
    p.block.attn.head_dim = 512;
    p.block.attn.rope_head_dim = 64;
    p.block.attn.q_lora_rank = 1280;
    p.block.attn.o_lora_rank = 1024;
    p.block.attn.o_groups = 8;
    p.block.attn.window_size = 128;
    p.block.ffn.dim = 5120;
    p.block.ffn.inter_dim = 2304;
    p.index_topk = 512;

    Transformer model;
    std::printf("[载入模型权重]\n");
    auto t0 = std::chrono::steady_clock::now();
    const bool loaded = model.load(loader, p, &err);
    auto t1 = std::chrono::steady_clock::now();
    check(loaded, "模型载入: " + err);
    if (!loaded) {
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }
    std::printf("  载入耗时 %.2f 秒\n\n",
                std::chrono::duration<double>(t1 - t0).count());

    // ---- 权重上传情况（诊断）----
    if (!p.gpu_devices.empty() && model.gpu_store().ready()) {
        int32_t n_gpu = 0, n_null = 0;
        for (int32_t l = 0; l < p.n_layers; ++l) {
            const MoeWeights& mw = model.layer_moe(l);
            if (mw.shared.gate.gpu && mw.shared.up.gpu && mw.shared.down.gpu) {
                ++n_gpu;
            } else {
                ++n_null;
                if (n_null <= 3) {
                    std::printf("  层 %d 共享专家未上 GPU: g=%p u=%p d=%p\n",
                                l, (void*)mw.shared.gate.gpu,
                                (void*)mw.shared.up.gpu,
                                (void*)mw.shared.down.gpu);
                }
            }
        }
        std::printf("[权重] 共享专家上 GPU %d 层, 未上 %d 层\n", n_gpu, n_null);
    }

    // ---- 单步前向 ----
    std::printf("[单步前向]\n");
    std::vector<float> logits(static_cast<size_t>(p.vocab_size), 0.0f);
    auto t2 = std::chrono::steady_clock::now();
    const bool fwd = model.forward_token(0, 0, logits.data(), &err);
    auto t3 = std::chrono::steady_clock::now();
    check(fwd, "单步前向: " + err);
    if (!fwd) {
        std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
        return 1;
    }
    const double step_sec = std::chrono::duration<double>(t3 - t2).count();
    std::printf("  耗时 %.2f 秒\n", step_sec);

    check(all_finite(logits.data(), p.vocab_size), "logits 应全为有限值");

    // logits 不应全零
    bool any_nonzero = false;
    for (float v : logits) {
        if (std::fabs(v) > 1e-9f) { any_nonzero = true; break; }
    }
    check(any_nonzero, "logits 不应全为零");

    // top-5
    auto top = topk(logits.data(), p.vocab_size, 5);
    std::printf("  top-5 logits:\n");
    for (const auto& kv : top) {
        std::printf("    token %6d  logit %10.4f\n", kv.second, kv.first);
    }
    check(top[0].first > top[4].first, "top-5 应严格降序");

    // ---- 第二个 token 的前向（pos=1）----
    {
        std::printf("[第二个 token 前向 pos=1]\n");
        std::vector<float> lg2(static_cast<size_t>(p.vocab_size), 0.0f);
        std::string e2;
        if (model.forward_token(top[0].second, 1, lg2.data(), &e2)) {
            auto t2b = topk(lg2.data(), p.vocab_size, 5);
            std::printf("  top-5:\n");
            for (const auto& kv : t2b) {
                std::printf("    token %6d  logit %10.4f\n", kv.second,
                            kv.first);
            }
        } else {
            std::printf("  失败: %s\n", e2.c_str());
        }
    }

    // token 0 和 BOS 的原始 logit（排查 generate 输出 0 的原因）
    std::printf("  [排查] logits[0]=%.4f  logits[bos]=%.4f  max=%.4f\n",
                logits[0],
                logits[static_cast<size_t>(tok.bos_id())],
                top[0].first);

    // ---- NLL / perplexity 模式 ----
    //
    // DSV41_PPL=<文本文件>    用我们的分词器编码后算 NLL，并把 id 序列写到
    //                         <文本文件>.ids，供 llama.cpp 侧复用同一串 id
    // DSV41_PPL_IDS=<id文件>  直接用给定的 token id 序列算 NLL
    //
    //   NLL = -(1/N) * sum log_softmax(logits_i)[ids[i+1]]
    //
    // 两边用同一串 id、同一段文本，就只比模型数值，不掺分词器和采样随机性。
    // 这是目前唯一可靠的「谁更准」判据 —— 贪心输出比谁通顺是不可靠的，
    // 因为纯贪心对这个模型一定会复读，两边只是复读方式不同。
    {
        const char* ppl_text = std::getenv("DSV41_PPL");
        const char* ppl_ids = std::getenv("DSV41_PPL_IDS");
        if (ppl_text != nullptr || ppl_ids != nullptr) {
            std::vector<int32_t> ids;
            if (ppl_ids != nullptr) {
                if (FILE* f = std::fopen(ppl_ids, "r")) {
                    int v = 0;
                    while (std::fscanf(f, "%d", &v) == 1) {
                        ids.push_back(v);
                    }
                    std::fclose(f);
                } else {
                    std::printf("打不开 %s\n", ppl_ids);
                    return 1;
                }
            } else {
                FILE* f = std::fopen(ppl_text, "rb");
                if (f == nullptr) {
                    std::printf("打不开 %s\n", ppl_text);
                    return 1;
                }
                std::string text;
                char buf[65536];
                size_t nr = 0;
                while ((nr = std::fread(buf, 1, sizeof(buf), f)) > 0) {
                    text.append(buf, nr);
                }
                std::fclose(f);
                ids = tok.encode(text);

                const std::string idpath = std::string(ppl_text) + ".ids";
                if (FILE* g = std::fopen(idpath.c_str(), "w")) {
                    for (size_t i = 0; i < ids.size(); ++i) {
                        std::fprintf(g, "%s%d", i ? " " : "", ids[i]);
                    }
                    std::fclose(g);
                }
                std::printf("[PPL] 文本 %zu 字节 -> %zu token，id 写入 %s\n",
                            text.size(), ids.size(), idpath.c_str());
            }

            const int32_t n_total = static_cast<int32_t>(ids.size());
            if (n_total < 2) {
                std::printf("[PPL] token 太少\n");
                return 1;
            }
            int32_t lim = n_total;
            if (lim > p.max_seq_len) {
                std::printf("[PPL] 截断到 max_seq_len=%d（DSV41_MAX_SEQ 可调大）\n",
                            p.max_seq_len);
                lim = p.max_seq_len;
            }

            std::vector<float> lg(static_cast<size_t>(p.vocab_size), 0.0f);
            double sum_nll = 0.0;
            int32_t cnt = 0;
            const auto q0 = std::chrono::steady_clock::now();
            for (int32_t i = 0; i + 1 < lim; ++i) {
                std::string e2;
                if (!model.forward_token(ids[static_cast<size_t>(i)], i,
                                         lg.data(), &e2)) {
                    std::printf("[PPL] 第 %d 步失败: %s\n", i, e2.c_str());
                    return 1;
                }
                float mx = lg[0];
                for (int32_t v = 1; v < p.vocab_size; ++v) {
                    if (lg[static_cast<size_t>(v)] > mx) {
                        mx = lg[static_cast<size_t>(v)];
                    }
                }
                double se = 0.0;
                for (int32_t v = 0; v < p.vocab_size; ++v) {
                    se += std::exp(
                        static_cast<double>(lg[static_cast<size_t>(v)] - mx));
                }
                const double lse = static_cast<double>(mx) + std::log(se);
                const int32_t tgt = ids[static_cast<size_t>(i + 1)];
                const double lp =
                    static_cast<double>(lg[static_cast<size_t>(tgt)]) - lse;
                sum_nll += -lp;
                ++cnt;
            }
            const auto q1 = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(q1 - q0).count();
            const double mean = sum_nll / static_cast<double>(cnt);
            std::printf("\n[PPL] token=%d  NLL=%.6f  PPL=%.4f\n", cnt, mean,
                        std::exp(mean));
            std::printf("[PPL] 速度 %.2f s/token（%.3f tok/s）\n",
                        secs / static_cast<double>(cnt),
                        static_cast<double>(cnt) / secs);
            return 0;
        }
    }

    // ---- 批量 prefill 验证钩子 ----
    //
    // 两个独立进程各跑一遍，比较「最后一个 token 的 logits」：
    //   顺序：DSV41_VERIFY_SEQ=1 DSV41_VERIFY_PREFILL_BATCH=n
    //   批量：                  DSV41_VERIFY_PREFILL_BATCH=n
    // 只比 logits —— 生成的 token 序列在 temp=0 下每次运行都不同（既有问题）。
    if (const char* pbn = std::getenv("DSV41_VERIFY_PREFILL_BATCH")) {
        const int32_t nb = std::atoi(pbn);
        if (nb > 0) {
            const int32_t nv = static_cast<int32_t>(logits.size());
            std::vector<int32_t> ids(static_cast<size_t>(nb) + 1);
            for (int32_t i = 0; i <= nb; ++i) ids[static_cast<size_t>(i)] = 100 + i;
            std::vector<float> lg(static_cast<size_t>(nv), 0.0f);
            std::string e3;
            const bool seq = (std::getenv("DSV41_VERIFY_SEQ") != nullptr);
            // CED 探针（DSV41_CED_PROBE=1）：
            //
            //   官方技术报告的 CED 架构说：upper half（decoder, l > L/2）的 KV 不是从
            //   自己的 H_l 投影，而是从第 L/2 层的 H_{L/2} 投影。若成立，则 prefill
            //   只需要让 encoder 半看全部位置、decoder 半只算**最后一个位置**。
            //
            //   A（默认批量）：一次 prefill 全部 nb 个 token，40 层都看 nb 个位置
            //   B（本探针）  ：prefill 前 nb-1 个 token（此时 40 层都只看这 nb-1 个），
            //                  再单独 forward_token 最后一个 token（40 层只看 1 个位置）
            //
            //   若 A 与 B 的 logits 一致 -> CED 成立，decoder 半的逐位置计算可以省掉；
            //   不一致 -> 不是 CED，decoder 半必须逐位置算。
            //
            //   注意：compressor_step 非幂等，A/B 必须在**两个独立进程**里跑，
            //   不能在同一进程里连跑两种模式。
            const bool ced_b = (std::getenv("DSV41_CED_PROBE") != nullptr) && nb >= 2;
            bool ok3 = true;
            if (seq) {
                for (int32_t i = 0; i <= nb && ok3; ++i) {
                    ok3 = model.forward_token(ids[static_cast<size_t>(i)], i,
                                              lg.data(), &e3);
                }
            } else if (ced_b) {
                ok3 = model.forward_token(ids[0], 0, lg.data(), &e3);
                if (ok3) {
                    ok3 = model.forward_prefill_batch(
                        ids.data() + 1, nb - 1, 1, lg.data(), &e3);
                }
                if (ok3) {
                    ok3 = model.forward_token(ids[static_cast<size_t>(nb)], nb,
                                              lg.data(), &e3);
                }
            } else {
                ok3 = model.forward_token(ids[0], 0, lg.data(), &e3);
                if (ok3) {
                    ok3 = model.forward_prefill_batch(
                        ids.data() + 1, nb, 1, lg.data(), &e3);
                }
            }
            std::printf("[PREFILL-BATCH] mode=%s nb=%d ",
                        seq ? "seq" : (ced_b ? "cedB(enc-only-for-n-1)" : "batch"), nb);
            if (!ok3) {
                std::printf("FAILED %s\n", e3.c_str());
                return 1;
            }
            double l2 = 0.0, mx = -1e30;
            int32_t ami = -1;
            for (int32_t v = 0; v < nv; ++v) {
                const double x = static_cast<double>(lg[static_cast<size_t>(v)]);
                l2 += x * x;
                if (x > mx) { mx = x; ami = v; }
            }
            std::printf("l2=%.10e argmax=%d max=%.6f\n", std::sqrt(l2), ami, mx);
            // 前 8 个 logits 原值，供逐位比对
            std::printf("[PREFILL-BATCH] head8=");
            for (int32_t v = 0; v < 8; ++v) {
                std::printf("%.9e ", static_cast<double>(lg[static_cast<size_t>(v)]));
            }
            std::printf("\n");
            return (g_fail == 0) ? 0 : 1;
        }
    }

    // ---- 生成 ----
    std::printf("\n[生成 %d 个 token]\n", n_gen);
    // 采样参数可用环境变量覆盖，便于做 temperature=0（贪心）对照。
    // 极端量化下温度可能不合适 —— 贪心能看出模型真正的偏好分布。
    SampleConfig cfg;
    cfg.temperature = 0.7f;
    cfg.top_p = 0.9f;
    cfg.repetition_penalty = 1.1f;
    if (const char* t = std::getenv("DSV41_TEMP")) {
        cfg.temperature = static_cast<float>(std::atof(t));
    }
    if (const char* p2 = std::getenv("DSV41_TOPP")) {
        cfg.top_p = static_cast<float>(std::atof(p2));
    }
    if (const char* rp = std::getenv("DSV41_REP")) {
        cfg.repetition_penalty = static_cast<float>(std::atof(rp));
    }
    std::printf("[采样] temp=%.2f top_p=%.2f rep=%.3f\n",
                cfg.temperature, cfg.top_p, cfg.repetition_penalty);

    std::vector<int32_t> prompt;
    // 用 BOS 作为 prompt
    prompt.push_back(tok.bos_id());

    std::vector<int32_t> gen;
    auto t4 = std::chrono::steady_clock::now();
    const bool ok = model.generate(prompt, n_gen, cfg, 12345, &gen, &err);
    auto t5 = std::chrono::steady_clock::now();
    check(ok, "生成: " + err);

    if (ok) {
        const double total = std::chrono::duration<double>(t5 - t4).count();
        const int64_t nfwd = model.forwards();
        std::printf("  生成 %zu 个 token，总耗时 %.2f 秒\n", gen.size(), total);
        std::printf("  累计前向 %lld 次，前向总耗时 %.2f 秒\n",
                    static_cast<long long>(nfwd), model.elapsed_seconds());
        if (nfwd > 0) {
            std::printf("  平均每 token %.2f 秒（%.3f tok/s）\n",
                        model.elapsed_seconds() / nfwd,
                        nfwd / std::max(1e-9, model.elapsed_seconds()));
        }

        std::printf("  生成 token id:");
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");

        // 解码看看
        std::vector<int32_t> all = prompt;
        for (int32_t id : gen) all.push_back(id);
        const std::string text = tok.decode(all);
        std::printf("  解码文本: \"%s\"\n", text.c_str());

        check(!gen.empty(), "应至少生成 1 个 token");
        bool in_range = true;
        for (int32_t id : gen) {
            if (id < 0 || id >= p.vocab_size) in_range = false;
        }
        check(in_range, "生成的 token 应在 vocab 范围内");
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
