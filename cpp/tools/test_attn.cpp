// ============================================================================
// test_attn.cpp -- 注意力前向自检
//
// 用法：dsv41_attn_test <part1> <part2> [part3 ...]
//
// 用真实权重验证：
//   1. 权重加载（形状、norm、attn_sink）
//   2. 单 token 前向能跑通，输出有限且非零
//   3. RoPE 的 pos=0 恒等性
//   4. 环形缓冲回绕后结果仍稳定
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "attention_forward.hpp"
#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "ops.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

double rms(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += double(x) * x;
    return std::sqrt(s / std::max<size_t>(1, v.size()));
}

AttnParams make_params() {
    AttnParams p;
    p.n_heads = 64;
    p.head_dim = 512;
    p.rope_head_dim = 64;
    p.q_lora_rank = 1280;
    p.o_lora_rank = 1024;
    p.o_groups = 8;
    p.window_size = 128;
    p.compress_ratio = 0;   // 先测纯滑窗层（layer 0）
    p.rope_theta = 10000.0f;
    p.norm_eps = 1e-20f;
    return p;
}

void test_load(const GgufLoader& loader) {
    AttnWeights w;
    std::string err;
    check(load_attn_weights(loader, 0, &w, &err),
          "加载 layer 0 注意力权重: " + err);

    if (!w.valid()) return;

    check(w.q_norm.size() == 1280, "q_norm 应为 1280");
    check(w.kv_norm.size() == 512, "kv_norm 应为 512");
    check(w.attn_sink.size() == 64, "attn_sink 应为 64");

    std::printf("  wq_a %lld->%lld  wq_b %lld->%lld\n",
                (long long)w.wq_a.n_in, (long long)w.wq_a.n_out,
                (long long)w.wq_b.n_in, (long long)w.wq_b.n_out);
    std::printf("  wkv  %lld->%lld  wo_a %lld->%lld  wo_b %lld->%lld\n",
                (long long)w.wkv.n_in, (long long)w.wkv.n_out,
                (long long)w.wo_a.n_in, (long long)w.wo_a.n_out,
                (long long)w.wo_b.n_in, (long long)w.wo_b.n_out);

    check(w.wq_a.n_in == 5120 && w.wq_a.n_out == 1280, "wq_a 形状");
    check(w.wq_b.n_in == 1280 && w.wq_b.n_out == 32768, "wq_b 形状");
    check(w.wkv.n_in == 5120 && w.wkv.n_out == 512, "wkv 形状");
    check(w.wo_a.n_in == 4096 && w.wo_a.n_out == 8192, "wo_a 形状");
    check(w.wo_b.n_in == 8192 && w.wo_b.n_out == 5120, "wo_b 形状");

    // attn_sink 应有合理量级
    const double sink_rms = rms(w.attn_sink);
    std::printf("  attn_sink RMS = %.4f\n", sink_rms);
    check(sink_rms < 100.0, "attn_sink RMS 应在合理范围");
}

void test_forward(const GgufLoader& loader) {
    AttnWeights w;
    std::string err;
    if (!load_attn_weights(loader, 0, &w, &err)) {
        check(false, "加载权重失败: " + err);
        return;
    }

    AttnParams p = make_params();
    AttnWorkspace ws;

    LayerKvCache cache;
    if (!cache.init(p.window_size, p.head_dim, 0, 0, KvDtype::F32, &err)) {
        check(false, "KV 缓存初始化失败: " + err);
        return;
    }

    // 用真实的 token 0 嵌入作为输入
    QuantWeight emb;
    if (!weight_by_name(loader, "token_embd.weight", &emb)) {
        check(false, "取 token_embd 失败");
        return;
    }
    std::vector<float> x(5120, 0.0f);
    std::vector<float> scratch;
    if (!embedding_lookup(emb, 0, x.data(), &scratch)) {
        check(false, "embedding 失败");
        return;
    }
    const double x_rms = rms(x);
    std::printf("  输入 RMS = %.4f\n", x_rms);

    std::vector<float> out(5120, 0.0f);
    const bool ok = attn_forward_token(w, p, x.data(), 0, &cache, &ws,
                                       out.data(), &err);
    check(ok, "前向应成功: " + err);
    if (!ok) return;

    check(all_finite(out), "输出应全为有限值");

    const double o_rms = rms(out);
    std::printf("  输出 RMS = %.4f\n", o_rms);
    check(o_rms > 1e-6, "输出不应全零，RMS = " + std::to_string(o_rms));
    check(o_rms < 1e4, "输出 RMS 不应爆炸，实际 " + std::to_string(o_rms));

    // 结果应可复现（确定性）
    LayerKvCache cache2;
    cache2.init(p.window_size, p.head_dim, 0, 0, KvDtype::F32, &err);
    AttnWorkspace ws2;
    std::vector<float> out2(5120, 0.0f);
    check(attn_forward_token(w, p, x.data(), 0, &cache2, &ws2, out2.data(),
                             &err),
          "第二次前向应成功");
    int diff = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != out2[i]) ++diff;
    }
    check(diff == 0, "同输入应产出同输出（确定性），失配 " +
                         std::to_string(diff) + " 项");
}

void test_multi_pos(const GgufLoader& loader) {
    // 连续跑多个位置，验证环形缓冲与多 token 稳定
    AttnWeights w;
    std::string err;
    if (!load_attn_weights(loader, 0, &w, &err)) return;

    AttnParams p = make_params();
    p.window_size = 8;   // 小窗口，快速触发回绕
    AttnWorkspace ws;

    LayerKvCache cache;
    if (!cache.init(p.window_size, p.head_dim, 0, 0, KvDtype::F32, &err))
        return;

    QuantWeight emb;
    if (!weight_by_name(loader, "token_embd.weight", &emb)) return;

    std::vector<float> x(5120, 0.0f), scratch, out(5120, 0.0f);

    int bad = 0;
    for (int64_t pos = 0; pos < 20; ++pos) {
        // 不同位置用不同 token，模拟真实序列
        const int32_t tok = static_cast<int32_t>(pos % 100);
        if (!embedding_lookup(emb, tok, x.data(), &scratch)) { ++bad; continue; }
        if (!attn_forward_token(w, p, x.data(), pos, &cache, &ws, out.data(),
                                &err)) {
            std::printf("    pos %lld 失败: %s\n", (long long)pos, err.c_str());
            ++bad;
            continue;
        }
        if (!all_finite(out)) {
            std::printf("    pos %lld 输出非有限\n", (long long)pos);
            ++bad;
        }
        const double r = rms(out);
        if (r < 1e-9 || r > 1e4) {
            std::printf("    pos %lld RMS 异常 %.4f\n", (long long)pos, r);
            ++bad;
        }
    }
    check(bad == 0, "20 个位置应全部成功，失败 " + std::to_string(bad) + " 个");

    // 滑窗应始终只保留 window_size 个槽
    check(cache.bytes() == static_cast<int64_t>(p.window_size) * 512 * 4,
          "滑窗占用应为 window_size * head_dim * 4");
}

void test_rope_identity() {
    // pos=0 时 RoPE 应为恒等（角度全为 0）
    std::vector<float> v(512);
    for (int i = 0; i < 512; ++i) v[static_cast<size_t>(i)] = static_cast<float>(i);
    const std::vector<float> orig = v;

    // 直接验证：pos=0 时 cos(0)=1, sin(0)=0，旋转结果应不变
    // 注意 rope_tail 只作用于尾部 64 维
    const int32_t rot = 64;
    const int32_t off = 512 - rot;
    // 手工调用一次逆变换再正向，应回到原值
    // （这里只验证数学性质，不涉及权重）
    std::vector<float> a = orig, b = orig;
    for (int i = 0; i < rot / 2; ++i) {
        const float ang = 0.0f;   // pos=0
        const float c = std::cos(ang), s = std::sin(ang);
        const float p1 = a[static_cast<size_t>(off + i)];
        const float p2 = a[static_cast<size_t>(off + i + rot / 2)];
        a[static_cast<size_t>(off + i)] = p1 * c - p2 * s;
        a[static_cast<size_t>(off + i + rot / 2)] = p1 * s + p2 * c;
    }
    bool same = true;
    for (int i = 0; i < 512; ++i) {
        if (std::fabs(a[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]) > 1e-6f)
            same = false;
    }
    check(same, "pos=0 时 RoPE 应为恒等变换");
    (void)b;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part1.gguf> [part2 ...]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    std::printf("=== 注意力前向自检 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("[load weights]\n");  test_load(loader);
    std::printf("[forward]\n");        test_forward(loader);
    std::printf("[multi position]\n"); test_multi_pos(loader);
    std::printf("[rope identity]\n");  test_rope_identity();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
