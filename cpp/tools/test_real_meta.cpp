// ============================================================================
// test_real_meta.cpp —— 用真实 GGUF 元数据验证 tokenizer 与 engram
//
// 用法：
//   dsv41_meta_test <part1> <part2> [part3 ...]
//
// 只读元数据与 engram 张量，不需要全部 217 GiB 到齐。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "engram.hpp"
#include "gguf_loader.hpp"
#include "tokenizer.hpp"

using namespace dsv41;

namespace {
int g_fail = 0;
int g_pass = 0;
void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part1> [part2 ...]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("=== 真实元数据验证 ===\n");
    std::printf("分片 %d  张量 %d\n\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    // ---- tokenizer ----
    std::printf("[tokenizer]\n");
    const auto& toks = loader.meta_str_array("tokenizer.ggml.tokens");
    const auto& merges = loader.meta_str_array("tokenizer.ggml.merges");
    const auto& types = loader.meta_int_array("tokenizer.ggml.token_type");
    std::printf("  tokens %zu  merges %zu  token_type %zu\n",
                toks.size(), merges.size(), types.size());

    check(toks.size() == 129280,
          "tokens 数应为 129280，实际 " + std::to_string(toks.size()));
    check(!merges.empty(), "merges 不应为空");
    check(types.size() == toks.size(), "token_type 数应与 tokens 一致");

    Tokenizer tok;
    if (tok.build(loader, &err)) {
        std::printf("  构建成功：vocab %d  bos=%d  eos=%d\n",
                    tok.vocab_size(), tok.bos_id(), tok.eos_id());
        check(tok.vocab_size() == 129280, "vocab 大小不符");
        check(tok.bos_id() == 0, "bos 应为 0");
        check(tok.eos_id() == 1, "eos 应为 1");

        // 编解码往返
        const char* samples[] = {"Hello", "hello world", "你好", "Hello, world!"};
        for (const char* s : samples) {
            auto ids = tok.encode(s);
            auto back = tok.decode(ids);
            std::printf("  %-14s -> %zu tokens -> \"%s\"\n", s, ids.size(),
                        back.c_str());
            check(!ids.empty(), std::string("编码 \"") + s + "\" 得到空序列");
            check(back == s, std::string("往返不一致: \"") + s + "\" vs \"" +
                                 back + "\"");
        }
    } else {
        std::printf("  构建失败: %s\n", err.c_str());
        check(false, "tokenizer 构建失败");
    }

    // ---- engram ----
    std::printf("\n[engram]\n");
    std::vector<EngramTable> tables;
    if (build_engram_tables(loader, &tables, &err)) {
        for (const auto& t : tables) {
            std::printf("  表%d  %lld 行  起始行 %lld  %8.2f GiB  ngram<=%lld\n",
                        t.index,
                        static_cast<long long>(t.n_rows),
                        static_cast<long long>(t.start_row),
                        static_cast<double>(t.bytes()) / (1ll << 30),
                        static_cast<long long>(t.max_ngram));
        }
        check(tables.size() == 2, "应有 2 张 engram 表");
        const int64_t total = tables[0].n_rows + tables[1].n_rows;
        check(total == 768022850,
              "两表行数之和应为 768022850，实际 " + std::to_string(total));

        // 单行字节 = 256/32*18 = 144
        check(kEngramRowBytes == 144, "engram 单行字节应为 144");

        // 实际取一行验证可读
        const TensorRef* t = loader.find("per_layer_token_embd.weight");
        check(t != nullptr, "找不到 engram 张量");
        if (t) {
            const uint8_t* p = loader.data(*t);
            check(p != nullptr, "engram 张量不可访问");
            if (p) {
                EngramCache cache;
                cache.attach(p, t->shape[1], 1024 * kEngramRowBytes, &err);
                // 取几行，验证可读且不崩
                for (int64_t r : {int64_t(0), int64_t(1), int64_t(1000),
                                  static_cast<int64_t>(t->shape[1]) - 1}) {
                    const uint8_t* row = cache.row(r);
                    check(row != nullptr,
                          "engram 第 " + std::to_string(r) + " 行不可读");
                }
                std::printf("  抽样读取 命中 %lld 未命中 %lld\n",
                            static_cast<long long>(cache.stats().hits),
                            static_cast<long long>(cache.stats().misses));

                // 反量化一行，检查结果有限
                std::vector<float> f(kEngramHeadDim, 0.0f);
                dequant_iq4nl_row(p, f.data(), kEngramHeadDim);
                bool finite = true;
                for (float v : f) if (!std::isfinite(v)) finite = false;
                check(finite, "IQ4_NL 反量化产生非有限值");
                std::printf("  首行反量化 前4值: %.4f %.4f %.4f %.4f\n",
                            f[0], f[1], f[2], f[3]);
            }
        }
    } else {
        std::printf("  %s\n", err.c_str());
        check(false, "engram 表构建失败");
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
