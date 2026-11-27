// diag_tensor_shape.cpp -- 打印指定名字的张量形状
//
// 用途：确认 hc_attn_fn / hc_ffn_fn 等 2-D 张量的真实维度，
// 验证 load_f32_vec 只反量化第 0 行是否真的丢数据。
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::printf("usage: %s <shard1> [shard2 ...] -- <pattern>\n",
                    argv[0]);
        return 2;
    }

    std::vector<std::string> shards;
    std::string pattern;
    bool after_dash = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") {
            after_dash = true;
            if (i + 1 < argc) pattern = argv[i + 1];
            break;
        }
        if (!after_dash) shards.push_back(a);
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("%-52s %-24s %-12s %s\n", "name", "shape", "type", "bytes");
    int n = 0;
    for (const auto& t : loader.all_tensors()) {
        if (!pattern.empty() && t.name.find(pattern) == std::string::npos) {
            continue;
        }
        std::string shape;
        for (size_t k = 0; k < t.shape.size(); ++k) {
            if (k) shape += "x";
            shape += std::to_string(t.shape[k]);
        }
        std::printf("%-52s %-24s %-12d %lld\n", t.name.c_str(), shape.c_str(),
                    static_cast<int>(t.type), (long long)t.n_bytes);
        if (++n >= 40) break;
    }
    std::printf("\n共 %d 个匹配\n", n);
    return 0;
}
