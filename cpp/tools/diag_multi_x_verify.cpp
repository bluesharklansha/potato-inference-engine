// ============================================================================
// diag_multi_x_verify.cpp —— 验证 ExpertStream::forward_multi_x
//
// 思路：同一份真实权重、同一个输入，分别走
//   A) es->forward(...)          单专家单 token（现有 decode 路径）
//   B) es->forward_multi_x(...)  S2 的「一个专家 × 一批 token」，n_tok=1
// 两者输出应当一致（Q5_K 逐位 / Q8_0 相对 1e-6）。
//
// 然后再测 n_tok=4（同一专家对 4 个不同输入各算一次），与 4 次 forward 对拍。
//
// 用法：diag_multi_x_verify <part1.gguf> [part2 ...]
// ============================================================================
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "expert_resident.hpp"
#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "moe_forward.hpp"

using namespace dsv41;

static int g_fail = 0;

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.push_back(argv[i]);
    if (shards.empty()) {
        std::printf("用法: %s <part1.gguf> [part2 ...]\n", argv[0]);
        return 2;
    }

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("=== forward_multi_x 验证 ===\n  分片 %d 张量 %d\n",
                loader.stats().n_shards, loader.stats().n_tensors);

    // 显存常驻（共享专家会上去）
    GpuWeightStore store;
    if (!store.init({0}, 128LL << 20, &err)) {
        std::printf("GpuWeightStore::init 失败: %s\n", err.c_str());
        return 1;
    }

    MoeWeights w;
    if (!load_moe_weights(loader, 0, &w, &err, &store)) {
        std::printf("load_moe_weights 失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("  层 0 MoE 权重就绪\n");

    const int32_t dim = 5120, inter = 2304, n_exp = 384;
    const float limit = 10.0f;

    // 常驻池 + 流
    ExpertResidentPool pool;
    ResidentConfig rc;
    rc.device = 0;
    rc.slot_bytes = 4LL << 20;
    rc.n_slots = 256;                 // 够放几十个专家
    if (!pool.init(rc, &err)) {
        std::printf("池 init 失败: %s\n", err.c_str());
        return 1;
    }
    ExpertStream es;
    if (!es.init(0, rc.slot_bytes, &err)) {
        std::printf("ExpertStream init 失败: %s\n", err.c_str());
        return 1;
    }
    es.set_resident_pool(&pool);
    es.set_layer(0);

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // ---- 测 n_tok = 1 和 4 ----
    for (int32_t n_tok : {1, 4}) {
        const int32_t expert = 7;
        std::vector<float> x(static_cast<size_t>(n_tok) * dim);
        for (auto& v : x) v = dist(rng);

        // A) 逐 token forward
        std::vector<float> ref(static_cast<size_t>(n_tok) * dim, 0.0f);
        bool okA = true;
        for (int32_t t = 0; t < n_tok && okA; ++t) {
            std::string e1;
            okA = es.forward(w.gate_exps, w.up_exps, w.down_exps, expert,
                             x.data() + static_cast<int64_t>(t) * dim,
                             ref.data() + static_cast<int64_t>(t) * dim, dim,
                             inter, limit, n_exp, &e1);
            if (!okA) std::printf("  [A] 第 %d 个失败: %s\n", t, e1.c_str());
        }
        if (!okA) {
            std::printf("  n_tok=%d: A 路径失败，跳过\n", n_tok);
            ++g_fail;
            continue;
        }

        // B) forward_multi_x（n_tok 个 token 共用一次权重加载）
        std::vector<int32_t> tok(static_cast<size_t>(n_tok));
        std::vector<float> wts(static_cast<size_t>(n_tok), 1.0f);
        for (int32_t t = 0; t < n_tok; ++t) tok[static_cast<size_t>(t)] = t;

        float* d_x = nullptr;
        float* d_out = nullptr;
        const size_t need = static_cast<size_t>(n_tok) * dim;
        cudaMalloc(&d_x, need * sizeof(float));
        cudaMalloc(&d_out, need * sizeof(float));
        cudaMemcpy(d_x, x.data(), need * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_out, 0, need * sizeof(float));
        std::vector<float> got(need, 0.0f);
        std::string e2;
        const bool okB = es.forward_multi_x(
            w.gate_exps, w.up_exps, w.down_exps, expert, d_x, dim, tok.data(),
            wts.data(), n_tok, d_out, dim, dim, inter, limit, n_exp, &e2);
        if (!okB) {
            std::printf("  [B] n_tok=%d 失败: %s\n", n_tok, e2.c_str());
            ++g_fail;
            cudaFree(d_x);
            cudaFree(d_out);
            continue;
        }
        cudaMemcpy(got.data(), d_out, need * sizeof(float),
                   cudaMemcpyDeviceToHost);

        // 对比
        size_t diff = 0;
        double max_abs = 0.0, scale = 0.0;
        for (size_t i = 0; i < need; ++i) {
            const double a = static_cast<double>(ref[i]);
            if (std::fabs(a) > scale) scale = std::fabs(a);
            if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
                ++diff;
                const double d =
                    std::fabs(a - static_cast<double>(got[i]));
                if (d > max_abs) max_abs = d;
            }
        }
        const double rel = (scale > 0.0) ? max_abs / scale : 0.0;
        if (diff == 0) {
            std::printf("  n_tok=%d: ✓ 逐位相同（%zu 个输出值）\n", n_tok, need);
        } else if (rel <= 1e-6) {
            std::printf("  n_tok=%d: ✓ 容差内（%zu/%zu 尾数不同，相对 %.2e）\n",
                        n_tok, diff, need, rel);
        } else {
            std::printf("  n_tok=%d: ★ 不一致 %zu/%zu，相对 %.3e\n", n_tok, diff,
                        need, rel);
            ++g_fail;
        }
        cudaFree(d_x);
        cudaFree(d_out);
    }

    // ---------------- phase 2: moe_forward_batch ----------------
    //
    // 用同一份真实权重，比较
    //   A) 逐 token moe_forward_token   （现有 decode 路径）
    //   B) moe_forward_batch            （S2 并集派任务）
    {
        MoeParams mp;
        mp.dim = dim;
        mp.inter_dim = inter;
        mp.n_experts = n_exp;
        mp.n_used = 6;
        mp.route_scale = 1.5f;
        mp.norm_topk = true;
        mp.gate_temp = 1.0f;
        mp.swiglu_limit = limit;

        for (int32_t n_tok : {1, 2, 4}) {
            MoeWorkspace ws_a;
            ws_a.expert_streams = {&es};
            ws_a.resident_pool = &pool;
            ws_a.last_layer = 0;

            std::vector<float> x(static_cast<size_t>(n_tok) * dim);
            for (auto& v : x) v = dist(rng);

            std::vector<float> ref(static_cast<size_t>(n_tok) * dim, 0.0f);
            bool okA = true;
            std::string eA;
            for (int32_t t = 0; t < n_tok && okA; ++t) {
                okA = moe_forward_token(
                    w, mp, x.data() + static_cast<int64_t>(t) * dim, &ws_a,
                    ref.data() + static_cast<int64_t>(t) * dim, &eA);
            }
            if (!okA) {
                std::printf("  [moe A] n_tok=%d 失败: %s\n", n_tok, eA.c_str());
                ++g_fail;
                continue;
            }

            MoeWorkspace ws_b;
            ws_b.expert_streams = {&es};
            ws_b.resident_pool = &pool;
            ws_b.last_layer = 0;

            std::vector<float> got(static_cast<size_t>(n_tok) * dim, 0.0f);
            std::string eB;
            const bool okB = moe_forward_batch(w, mp, x.data(), dim, n_tok,
                                              &ws_b, got.data(), dim, &eB);
            if (!okB) {
                std::printf("  [moe B] n_tok=%d 失败: %s\n", n_tok, eB.c_str());
                ++g_fail;
                continue;
            }

            size_t diff = 0;
            double max_abs = 0.0, scale = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double a = static_cast<double>(ref[i]);
                if (std::fabs(a) > scale) scale = std::fabs(a);
                const double d = std::fabs(a - static_cast<double>(got[i]));
                if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++diff;
                if (d > max_abs) max_abs = d;
            }
            const double rel = (scale > 0.0) ? max_abs / scale : 0.0;
            if (rel <= 1e-5) {
                std::printf("  moe_batch n_tok=%d: ✓ 相对 %.2e（%zu/%zu 尾数不同）\n",
                            n_tok, rel, diff, got.size());
            } else {
                std::printf("  moe_batch n_tok=%d: ★ 相对 %.3e 超差（%zu/%zu）\n",
                            n_tok, rel, diff, got.size());
                ++g_fail;
            }
        }
    }

    std::printf("\n=== %s（%d 项失败）===\n", g_fail == 0 ? "全部通过" : "有失败",
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
