// ============================================================================
// test_compress.cpp -- CSA2 压缩 KV 路径自检
//
// 用法：dsv41_compress_test <part3.gguf>   （层 20 在 part3）
//
// 验证：
//   1. 压缩/索引权重加载（真实张量名与形状）
//   2. compressor 在 ratio=1 / ratio=2 下的产出时机
//   3. ratio=2 时两组池化结果不同（不是简单复制）
//   4. indexer 打分有限、非负（relu 后）
//   5. latent 的 RoPE 只在尾部 rope_head_dim
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "csa2_compress.hpp"
#include "gguf_loader.hpp"
#include "kv_cache.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool near(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

CompressParams make_params(int32_t ratio) {
    CompressParams p;
    p.dim = 5120;
    p.head_dim = 512;
    p.rope_head_dim = 64;
    p.q_lora_rank = 1280;
    p.compress_ratio = ratio;
    p.index_n_heads = 32;
    p.index_head_dim = 128;
    p.index_topk = 512;
    p.norm_eps = 1e-20f;
    return p;
}

void test_load(const GgufLoader& loader) {
    CompressWeights w;
    std::string err;

    // 层 20 是 kv_source + index_source
    check(load_compress_weights(loader, 20, true, true, &w, &err),
          "载入层 20 压缩权重: " + err);
    if (!w.compressor_valid() || !w.indexer_valid()) return;

    std::printf("  compressor_kv  %lld -> %lld\n",
                (long long)w.compressor_kv.n_in,
                (long long)w.compressor_kv.n_out);
    check(w.compressor_kv.n_in == 5120 && w.compressor_kv.n_out == 512,
          "compressor_kv 应为 5120 -> 512");
    check(w.compressor_norm.size() == 512, "compressor_norm 应为 512");

    check(w.indexer_attn_k.n_in == 512 && w.indexer_attn_k.n_out == 128,
          "indexer_attn_k 应为 512 -> 128");
    check(w.indexer_attn_q_b.n_in == 1280,
          "indexer_attn_q_b n_in 应为 1280");
    check(w.indexer_attn_q_b.n_out == 32 * 128,
          "indexer_attn_q_b n_out 应为 32*128=" + std::to_string(32 * 128) +
              "，实际 " + std::to_string(w.indexer_attn_q_b.n_out));
    check(w.indexer_proj.n_in == 5120 && w.indexer_proj.n_out == 32,
          "indexer_proj 应为 5120 -> 32");
    check(w.indexer_k_norm.size() == 128, "indexer_k_norm 应为 128");

    std::printf("  indexer_attn_q_b %lld -> %lld\n",
                (long long)w.indexer_attn_q_b.n_in,
                (long long)w.indexer_attn_q_b.n_out);

    // 层 0 应该是纯滑窗（没有 compressor）
    CompressWeights w0;
    std::string e0;
    const bool ok0 = load_compress_weights(loader, 0, true, true, &w0, &e0);
    check(!ok0 || !w0.compressor_valid(),
          "层 0 不应有 compressor（ratio=0）");
}

void test_compressor_ratio2(const GgufLoader& loader) {
    CompressWeights w;
    std::string err;
    if (!load_compress_weights(loader, 20, true, true, &w, &err)) return;

    CompressParams p = make_params(2);
    CompressWorkspace ws;

    // 两个不同的输入
    std::vector<float> x0(5120), x1(5120);
    for (int i = 0; i < 5120; ++i) {
        x0[static_cast<size_t>(i)] = static_cast<float>((i * 13) % 97 - 48) * 0.01f;
        x1[static_cast<size_t>(i)] = static_cast<float>((i * 29) % 89 - 44) * 0.01f;
    }

    std::vector<float> lat(512, 0.0f);

    // pos=0：组未满，不应产出
    const bool r0 = compressor_step(w, p, x0.data(), 0, &ws, lat.data(), &err);
    check(!r0, "pos=0 时 ratio=2 的组未满，不应产出");

    // pos=1：组满，应产出
    const bool r1 = compressor_step(w, p, x1.data(), 1, &ws, lat.data(), &err);
    check(r1, "pos=1 时组满，应产出");

    const std::vector<float> lat_a = lat;
    check(all_finite(lat_a), "latent 应全为有限值");

    double ss = 0;
    for (float v : lat_a) ss += double(v) * v;
    const double rms_a = std::sqrt(ss / 512);
    std::printf("  组 0 latent RMS = %.4f\n", rms_a);
    check(rms_a > 1e-9 && rms_a < 1e3, "latent RMS 应在合理范围");

    // 第二组：pos=2,3，用 **不同** 的输入（否则两组 latent 必然相同）
    std::vector<float> x2(5120), x3(5120);
    for (int i = 0; i < 5120; ++i) {
        x2[static_cast<size_t>(i)] = static_cast<float>((i * 41) % 67 - 33) * 0.02f;
        x3[static_cast<size_t>(i)] = static_cast<float>((i * 53) % 59 - 29) * 0.03f;
    }
    compressor_step(w, p, x2.data(), 2, &ws, lat.data(), &err);
    const bool r3 = compressor_step(w, p, x3.data(), 3, &ws, lat.data(), &err);
    check(r3, "第二组也应产出");

    // 两组 latent 应该不同（输入不同）
    int diff = 0;
    for (int i = 0; i < 512; ++i) {
        if (std::fabs(lat[static_cast<size_t>(i)] - lat_a[static_cast<size_t>(i)]) > 1e-9f)
            ++diff;
    }
    check(diff > 400, "两组输入不同，latent 应显著不同，实际只有 " +
                          std::to_string(diff) + " 维不同");
}

void test_compressor_ratio1(const GgufLoader& loader) {
    // ratio=1：每步都产出，纯投影
    CompressWeights w;
    std::string err;
    if (!load_compress_weights(loader, 20, true, true, &w, &err)) return;

    CompressParams p = make_params(1);
    CompressWorkspace ws;

    std::vector<float> x(5120);
    for (int i = 0; i < 5120; ++i)
        x[static_cast<size_t>(i)] = static_cast<float>((i * 7) % 53 - 26) * 0.01f;

    std::vector<float> lat(512, 0.0f);
    int produced = 0;
    for (int64_t pos = 0; pos < 5; ++pos) {
        if (compressor_step(w, p, x.data(), pos, &ws, lat.data(), &err))
            ++produced;
    }
    check(produced == 5, "ratio=1 时每步都应产出，实际 " +
                             std::to_string(produced) + "/5");
    check(all_finite(lat), "ratio=1 latent 应有限");
}

void test_write_latent_rope() {
    // latent 写入缓存时加 RoPE，只影响尾部 rope_head_dim
    LayerKvCache cache;
    std::string err;
    if (!cache.init(8, 512, 2, 64, KvDtype::F32, &err)) {
        check(false, "cache init: " + err);
        return;
    }

    std::vector<float> lat(512);
    for (int i = 0; i < 512; ++i) lat[static_cast<size_t>(i)] = 1.0f;

    check(write_compress_latent(&cache, lat.data(), 512, 64, 0, 0, 160000.0f),
          "write_compress_latent 应成功");

    std::vector<float> got(512, 0.0f);
    check(cache.read_compress(0, got.data()), "read_compress 应成功");

    // 前 448 维（nope）不受 RoPE 影响
    bool nope_same = true;
    for (int i = 0; i < 512 - 64; ++i) {
        if (!near(got[static_cast<size_t>(i)], 1.0f, 1e-5f)) nope_same = false;
    }
    check(nope_same, "nope 部分应保持原值");

    // 尾部 64 维被旋转：group 0 的 RoPE 角度为 0，所以也应保持
    // 用 group 1 验证旋转生效
    check(write_compress_latent(&cache, lat.data(), 512, 64, 1, 0, 160000.0f),
          "写 group 1");
    check(cache.read_compress(1, got.data()), "读 group 1");

    bool rotated = false;
    for (int i = 512 - 64; i < 512; ++i) {
        if (!near(got[static_cast<size_t>(i)], 1.0f, 1e-3f)) rotated = true;
    }
    check(rotated, "group 1 的尾部应被 RoPE 改变（group 0 角度为 0 不变）");
}

void test_indexer_scores(const GgufLoader& loader) {
    CompressWeights w;
    std::string err;
    if (!load_compress_weights(loader, 20, true, true, &w, &err)) return;

    CompressParams p = make_params(2);
    IndexWorkspace ws;

    const int32_t n_pos = 8;
    const int32_t idx_dim = 128;
    ws.reserve(p, n_pos);

    // 造 index_k 表
    std::vector<float> index_k(static_cast<size_t>(n_pos) * idx_dim, 0.0f);
    for (int t = 0; t < n_pos; ++t) {
        for (int d = 0; d < idx_dim; ++d) {
            index_k[static_cast<size_t>(t) * idx_dim + static_cast<size_t>(d)] =
                static_cast<float>(((t * 11 + d * 7) % 41) - 20) * 0.02f;
        }
    }

    std::vector<float> qr(1280), x(5120);
    for (int i = 0; i < 1280; ++i)
        qr[static_cast<size_t>(i)] = static_cast<float>((i * 17) % 71 - 35) * 0.01f;
    for (int i = 0; i < 5120; ++i)
        x[static_cast<size_t>(i)] = static_cast<float>((i * 23) % 83 - 41) * 0.01f;

    std::vector<float> scores(static_cast<size_t>(n_pos), 0.0f);
    const bool ok = indexer_scores_layer(w, p, qr.data(), x.data(),
                                         index_k.data(), n_pos, 32, &ws,
                                         scores.data(), &err);
    check(ok, "indexer 打分: " + err);
    if (!ok) return;

    check(all_finite(scores), "scores 应全为有限值");

    // 注意：官方公式是 score = Σ_h relu(dot(q_h,k)) * weights_h
    // relu 只作用在 dot 上，weights **可以为负**，
    // 所以最终 score **可以为负**。这里不能断言非负。
    //
    // 但 relu 保证每个 dot 贡献非负，因此若所有权重同号，分数会同号。
    // 这里只验证有限性与非全零。

    std::printf("  scores: ");
    for (float s : scores) std::printf("%.4f ", s);
    std::printf("\n");

    // 不应全为 0（除非所有权重都是负的）
    bool any = false;
    for (float s : scores) if (std::fabs(s) > 1e-9f) any = true;
    check(any, "scores 不应全为 0");

    // 不同位置应得到不同分数
    bool distinct = false;
    for (int i = 0; i < n_pos && !distinct; ++i)
        for (int j = i + 1; j < n_pos; ++j)
            if (std::fabs(scores[static_cast<size_t>(i)] -
                          scores[static_cast<size_t>(j)]) > 1e-9f)
                distinct = true;
    check(distinct, "不同位置的分数应不同");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part3.gguf>\n", argv[0]);
        return 2;
    }
    std::printf("=== CSA2 压缩路径自检 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1]}, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }
    std::printf("张量 %d\n\n", loader.stats().n_tensors);

    std::printf("[load weights]\n");        test_load(loader);
    std::printf("[compressor ratio=2]\n");  test_compressor_ratio2(loader);
    std::printf("[compressor ratio=1]\n");  test_compressor_ratio1(loader);
    std::printf("[latent rope]\n");         test_write_latent_rope();
    std::printf("[indexer scores]\n");      test_indexer_scores(loader);

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
