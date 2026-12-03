// ============================================================================
// diag_determinism.cpp -- 同一进程内重复前向，检查 logits 是否可复现
//
// 背景：e2e_test 每次运行生成的 token 都不同，即使跑两次同一个二进制。
//       先确认是「跨进程不确定」还是「同进程内就不确定」。
//
// 如果是同进程内两次前向不同 -> 存在未初始化内存或竞态
// 如果同进程内相同、跨进程不同 -> 某个全局/静态状态未初始化
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {

double diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30;
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return mx;
}

void top5(const std::vector<float>& v, const char* tag) {
    std::vector<int32_t> idx(v.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int32_t a, int32_t b) { return v[a] > v[b]; });
    std::printf("  %-10s", tag);
    for (int i = 0; i < 5; ++i) {
        std::printf(" %d:%.4f", idx[static_cast<size_t>(i)],
                    v[static_cast<size_t>(idx[static_cast<size_t>(i)])]);
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    bool use_gpu = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu") { use_gpu = false; continue; }
        shards.push_back(a);
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }

    ModelParams p;
    p.vocab_size = 129280;
    p.max_seq_len = 64;
    p.kv_dtype = KvDtype::I8;
    if (use_gpu) p.gpu_devices = {0};
    p.engram_cache_bytes = 1LL << 30;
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

    Transformer m;
    if (!m.load(loader, p, &err)) {
        std::printf("load: %s\n", err.c_str());
        return 1;
    }
    std::printf("GPU: %s\n", use_gpu ? "on" : "off");

    std::vector<float> l0(static_cast<size_t>(p.vocab_size), 0.0f);
    std::vector<float> l1(static_cast<size_t>(p.vocab_size), 0.0f);
    std::vector<float> l2(static_cast<size_t>(p.vocab_size), 0.0f);

    // 同一个 token、同一个位置，连续三次
    std::printf("\n=== 同进程内重复前向（token 0, pos 0）===\n");
    if (!m.forward_token(0, 0, l0.data(), &err)) {
        std::printf("fwd1: %s\n", err.c_str());
        return 1;
    }
    top5(l0, "第1次");

    // 第二个 Transformer 实例（模拟新进程的最初状态）
    Transformer m2;
    if (!m2.load(loader, p, &err)) {
        std::printf("load2: %s\n", err.c_str());
        return 1;
    }
    if (!m2.forward_token(0, 0, l1.data(), &err)) {
        std::printf("fwd2: %s\n", err.c_str());
        return 1;
    }
    top5(l1, "第2实例");

    if (!m2.forward_token(0, 0, l2.data(), &err)) {
        std::printf("fwd3: %s\n", err.c_str());
        return 1;
    }
    top5(l2, "第2实例再");

    std::printf("\n=== 差值 ===\n");
    std::printf("  实例1 vs 实例2 : %.3e\n", diff(l0, l1));
    std::printf("  实例2 两次连续 : %.3e\n", diff(l1, l2));
    return 0;
}
