// diag_layer_matrix.cpp -- 打印 40 层的压缩/索引相关张量存在性
//
// 只读 GGUF 头，不加载权重、不建 GPU，秒级完成。
//
// 用途：确定每层该走哪条 attention 分支。
// 官方依据（model.py）：
//   Attention.__init__ 614-699：
//     is_kv_source    = layer_id in kv_source_layers    -> 有 Compressor
//     is_index_source = layer_id in index_source_layers -> 有 Indexer
//     Compressor.__init__ 447：compress_ratio > 1 才建 wgate
//
// 输出矩阵列：
//   ratio   该层 compress_ratios[l]
//   kv      blk.N.attn_compressor_kv.weight     （Compressor.wkv）
//   gate    blk.N.attn_compressor_gate.weight   （Compressor.wgate，ratio>1 才有）
//   cnorm   blk.N.attn_compressor_norm.weight   （Compressor.norm）
//   idxK    blk.N.indexer_attn_k.weight         （Indexer 的 k 投影）
//   idxQ    blk.N.indexer_attn_q_b.weight
//   idxP    blk.N.indexer_proj.weight
//   idxN    blk.N.indexer_k_norm.weight
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) {
        std::printf("usage: %s <shard...>\n", argv[0]);
        return 2;
    }

    dsv41::GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    // 官方 compress_ratios（config.json）
    static const int32_t kRatios[40] = {
        0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

    // 官方的两个层集合
    static const int32_t kKvSrc[] = {2, 8, 14, 20};
    static const int32_t kIdxSrc[] = {2, 8, 14, 20, 24, 28, 32, 36};

    auto in_set = [](const int32_t* arr, int32_t n, int32_t v) {
        for (int32_t i = 0; i < n; ++i) {
            if (arr[i] == v) return true;
        }
        return false;
    };

    std::printf("%-4s %-6s %-4s %-4s %-4s %-4s %-4s %-4s %-4s | %-8s %-8s\n",
                "L", "ratio", "kv", "gate", "cnorm", "idxK", "idxQ", "idxP",
                "idxN", "is_kvsrc", "is_idxs");

    int32_t bad_ratio = 0, bad_gate = 0, bad_kv = 0, bad_idx = 0;
    for (int32_t l = 0; l < 40; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        auto has = [&](const char* suffix) -> int {
            return loader.find(pre + suffix) != nullptr ? 1 : 0;
        };
        const int kv = has("attn_compressor_kv.weight");
        const int gate = has("attn_compressor_gate.weight");
        const int cnorm = has("attn_compressor_norm.weight");
        const int idxK = has("indexer.attn_k.weight");
        const int idxQ = has("indexer.attn_q_b.weight");
        const int idxP = has("indexer.proj.weight");
        const int idxN = has("indexer.k_norm.weight");

        const int32_t r = kRatios[l];
        const bool is_kvsrc = in_set(kKvSrc, 4, l);
        const bool is_idxs = in_set(kIdxSrc, 8, l);

        // 判据检查
        // 1) kv_source 层必须有 compressor 三件套
        if (is_kvsrc && !(kv && cnorm)) {
            ++bad_kv;
            std::printf("  !! L%02d 是 kv_source 但缺 compressor_kv/norm\n", l);
        }
        // 2) 非 kv_source 层不该有 compressor 权重（官方不 own compressor）
        if (!is_kvsrc && kv) {
            std::printf("  ?? L%02d 非 kv_source 但有 compressor_kv\n", l);
        }
        // 3) gate 只在 ratio > 1 时需要
        if (r > 1 && is_kvsrc && !gate) {
            ++bad_gate;
            std::printf("  !! L%02d ratio=%d 但缺 gate\n", l, r);
        }
        if (r == 1 && gate) {
            std::printf("  ?? L%02d ratio=1 却有 gate（官方不需要）\n", l);
        }
        // 4) index_source 层必须有 indexer 四件套
        if (is_idxs && !(idxK && idxQ && idxP && idxN)) {
            ++bad_idx;
            std::printf("  !! L%02d 是 index_source 但缺 indexer 权重"
                        " (K=%d Q=%d P=%d N=%d)\n",
                        l, idxK, idxQ, idxP, idxN);
        }
        if (!is_idxs && (idxK || idxQ || idxP || idxN)) {
            std::printf("  ?? L%02d 非 index_source 却有部分 indexer 权重"
                        " (K=%d Q=%d P=%d N=%d)\n",
                        l, idxK, idxQ, idxP, idxN);
        }

        std::printf("%-4d %-6d %-4d %-4d %-4d %-4d %-4d %-4d %-4d | %-8s %-8s\n",
                    l, r, kv, gate, cnorm, idxK, idxQ, idxP, idxN,
                    is_kvsrc ? "YES" : "-", is_idxs ? "YES" : "-");
    }

    std::printf("\n=== 汇总 ===\n");
    std::printf("  ratio>1 但缺 gate 的 kv_source 层: %d\n", bad_gate);
    std::printf("  kv_source 但缺 compressor 的层:    %d\n", bad_kv);
    std::printf("  index_source 但缺 indexer 的层:    %d\n", bad_idx);

    // 统计每层到底有没有「压缩能力」
    int32_t n_can_compress = 0, n_have_idx = 0;
    for (int32_t l = 0; l < 40; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        if (kRatios[l] > 0 &&
            loader.find(pre + "attn_compressor_kv.weight") != nullptr) {
            ++n_can_compress;
        }
        if (loader.find(pre + "indexer.attn_k.weight") != nullptr) ++n_have_idx;
    }
    std::printf("\n  有 compressor 权重的层: %d（官方 kv_source 应为 4）\n",
                n_can_compress);
    std::printf("  有 indexer 权重的层:    %d（官方 index_source 应为 8）\n",
                n_have_idx);
    return 0;
}
