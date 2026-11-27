// 在 Transformer 外部逐层调用，累计各阶段耗时
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "block_forward.hpp"
#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "moe_forward.hpp"
#include "expert_stream.hpp"
#include "mhc.hpp"
#include "ops.hpp"
#include "tokenizer.hpp"

using namespace dsv41;

namespace {
double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t).count();
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2], argv[3], argv[4]}, &err)) return 1;

    GpuWeightStore store;
    if (!store.init({0}, 0, &err)) {
        std::printf("store: %s\n", err.c_str());
        return 1;
    }
    ExpertStream es;
    if (!es.init(0, 16LL << 20, &err)) {
        std::printf("es: %s\n", err.c_str());
        return 1;
    }

    // 加载全部 40 层
    const int32_t NL = 40;
    std::vector<BlockWeights> layers(NL);
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t l = 0; l < NL; ++l) {
        std::string e;
        if (!load_block_weights(loader, l, &layers[l], &e, &store)) {
            std::printf("layer %d: %s\n", l, e.c_str());
            return 1;
        }
    }
    std::printf("载入 %d 层: %.2f 秒\n", NL, ms(t0) / 1000);
    std::printf("%s", store.describe().c_str());

    // BlockParams（与 Transformer 一致）
    BlockParams bp;
    bp.dim = 5120;
    bp.hc_mult = 4;
    bp.attn.n_heads = 64;
    bp.attn.head_dim = 512;
    bp.attn.rope_head_dim = 64;
    bp.attn.q_lora_rank = 1280;
    bp.attn.o_lora_rank = 1024;
    bp.attn.o_groups = 8;
    bp.attn.window_size = 128;
    bp.ffn.dim = 5120;
    bp.ffn.inter_dim = 2304;

    const int ratios[40] = {
        0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};

    std::vector<BlockParams> bps(NL);
    std::vector<BlockWorkspace> bws(NL);
    std::vector<LayerKvCache> caches(NL);
    for (int32_t l = 0; l < NL; ++l) {
        bps[l] = bp;
        bps[l].attn.compress_ratio = ratios[l];
        std::string ce;
        caches[l].init(128, 512, ratios[l], ratios[l] > 0 ? 8 : 0,
                       KvDtype::I8, &ce);
        bws[l].reserve(bps[l], 16);
        bws[l].ffn_ws.expert_stream = &es;
    }

    std::vector<float> stream(static_cast<size_t>(4) * 5120, 0.1f);
    std::vector<float> pre(4, 0.25f), pre_next(4, 0.25f);

    auto t_all = std::chrono::steady_clock::now();
    for (int32_t l = 0; l < NL; ++l) {
        std::string e;
        if (!block_forward_token(layers[l], bps[l], stream.data(), pre.data(),
                                 pre_next.data(), 0, &caches[l], &bws[l], &e)) {
            std::printf("layer %d forward: %s\n", l, e.c_str());
            return 1;
        }
        std::memcpy(pre.data(), pre_next.data(), 4 * sizeof(float));
    }
    std::printf("\n40 层 Block 前向: %.2f 秒\n", ms(t_all) / 1000);
    std::printf("%s", es.describe().c_str());

    // LM head
    {
        QuantWeight head;
        if (weight_by_name(loader, "output.weight", &head)) {
            std::vector<float> h(5120, 0.1f);
            std::vector<float> lg(static_cast<size_t>(head.n_out), 0.0f);
            std::vector<float> sc;
            const GpuTensor* gt = store.ensure(loader, "output.weight", &err);
            auto t = std::chrono::steady_clock::now();
            if (gt) gpu_matvec(*gt, h.data(), lg.data(), &err);
            std::printf("LM head (GPU): %.2f 秒\n", ms(t) / 1000);
        }
    }
    return 0;
}
