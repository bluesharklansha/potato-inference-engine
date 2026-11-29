// diag_token_text.cpp -- 查 token id 对应的文本
//
// 用途：判断 top-1 到底是哪个字。
// 已知的历史数字：
//   29912 -> "她"（早期版本输出 "她在盛世享..."）
//   12385 -> ?（当前版本输出 "那里..."）
//
// 如果 12385 是 "那里" 的 "那"，说明模型在 BOS 后选了 "那" 而不是 "她"，
// 两者都是合法的中文开头，差距可能没有想象中大。
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "tokenizer.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) return 2;

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    dsv41::Tokenizer tok;
    if (!tok.build(loader, &err)) {
        std::printf("tokenizer 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("vocab = %d\n\n", tok.vocab_size());

    const int32_t ids[] = {1613, 343, 1204, 223, 14, 65, 78, 91, 16};
    std::printf("%-8s %s\n", "id", "text");
    for (int32_t id : ids) {
        std::string s = tok.decode(std::vector<int32_t>{id});
        std::printf("%-8d \"%s\"\n", id, s.c_str());
    }

    // 也解一下完整序列
    std::printf("\n=== 序列解码 ===\n");
    const std::vector<int32_t> seq_a = {29912, 79061, 5031, 77991, 19340,
                                        21045, 126363, 48208};
    const std::vector<int32_t> seq_b = {12385, 582, 582, 582, 5142,
                                        5142, 201, 31587};
    std::printf("seq_a (历史): %s\n", tok.decode(seq_a).c_str());
    std::printf("seq_b (现在): %s\n", tok.decode(seq_b).c_str());
    return 0;
}
