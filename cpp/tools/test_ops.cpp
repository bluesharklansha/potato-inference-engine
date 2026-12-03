// ============================================================================
// test_ops.cpp —— 基础算子、MoE 路由、采样、engram 的自检
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "engram.hpp"
#include "moe.hpp"
#include "ops.hpp"
#include "sampling.hpp"
#include "tokenizer.hpp"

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

// ---- RMSNorm ----
void test_rms_norm() {
    const int32_t n = 8;
    std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> w(n, 1.0f);
    std::vector<float> out(n, 0.0f);
    rms_norm(x.data(), w.data(), out.data(), n, 1e-6f);

    // 手算校验：rms = sqrt(mean(x^2)) = sqrt(204/8) = sqrt(25.5)
    double ss = 0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float rms = static_cast<float>(std::sqrt(ss / n + 1e-6));
    bool ok = true;
    for (int32_t i = 0; i < n; ++i) {
        if (!near(out[static_cast<size_t>(i)], x[static_cast<size_t>(i)] / rms, 1e-5f))
            ok = false;
    }
    check(ok, "RMSNorm 数值不符");

    // 权重为 2 时应翻倍
    std::vector<float> w2(n, 2.0f);
    std::vector<float> out2(n, 0.0f);
    rms_norm(x.data(), w2.data(), out2.data(), n, 1e-6f);
    check(near(out2[0], out[0] * 2.0f, 1e-5f), "RMSNorm 权重未生效");
}

// ---- softmax ----
void test_softmax() {
    std::vector<float> x = {1, 2, 3, 4};
    std::vector<float> orig = x;
    softmax(x.data(), 4);
    double sum = 0;
    for (float v : x) sum += v;
    check(std::fabs(sum - 1.0) < 1e-6, "softmax 和不为 1");

    // 顺序应保持
    check(x[3] > x[2] && x[2] > x[1] && x[1] > x[0], "softmax 顺序被打乱");

    // 极值稳定：不产生 NaN
    std::vector<float> big = {1000.0f, 1001.0f, 999.0f};
    softmax(big.data(), 3);
    bool finite = true;
    for (float v : big) if (!std::isfinite(v)) finite = false;
    check(finite, "softmax 在极值下产生非有限值");
}

// ---- SwiGLU ----
void test_swiglu() {
    std::vector<float> g = {0.0f, 1.0f, -1.0f};
    std::vector<float> u = {1.0f, 2.0f, 3.0f};
    std::vector<float> out(3, 0.0f);
    swiglu(g.data(), u.data(), out.data(), 3, 0.0f);   // 不 clamp

    // silu(0)=0, silu(1)=1/(1+e^-1)≈0.7311, silu(-1)≈-0.2689
    check(near(out[0], 0.0f, 1e-6f), "SwiGLU silu(0) 应为 0");
    check(near(out[1], 0.7310586f * 2.0f, 1e-4f), "SwiGLU silu(1) 不符");
    check(near(out[2], -0.2689414f * 3.0f, 1e-4f), "SwiGLU silu(-1) 不符");

    // clamp：V4.1 的 swiglu_limit = 10.0
    // gate=20 应被 clamp 到 10，结果 = silu(10) * up
    {
        std::vector<float> g2 = {20.0f};
        std::vector<float> u2 = {1.0f};
        std::vector<float> o2(1, 0.0f);
        swiglu(g2.data(), u2.data(), o2.data(), 1, 10.0f);
        const float silu10 = 10.0f / (1.0f + std::exp(-10.0f));
        check(near(o2[0], silu10, 1e-5f),
              "SwiGLU clamp 未生效：gate=20 应等价于 gate=10");

        // 未超限时不受影响
        std::vector<float> g3 = {5.0f};
        std::vector<float> o3(1, 0.0f);
        swiglu(g3.data(), u2.data(), o3.data(), 1, 10.0f);
        const float silu5 = 5.0f / (1.0f + std::exp(-5.0f));
        check(near(o3[0], silu5, 1e-5f), "SwiGLU clamp 误伤了未超限值");
    }
}

// ---- matvec ----
void test_matvec() {
    // W = [[1,2],[3,4]], x=[1,1] -> y=[3,7]
    std::vector<float> W = {1, 2, 3, 4};
    std::vector<float> x = {1, 1};
    std::vector<float> y(2, 0.0f);
    matvec(W.data(), x.data(), y.data(), 2, 2);
    check(near(y[0], 3.0f, 1e-6f) && near(y[1], 7.0f, 1e-6f), "matvec 结果不符");
}

// ---- KV 量化 ----
void test_kv_quant() {
    const int32_t n = 128;
    std::vector<float> x(static_cast<size_t>(n));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) v = dist(rng);

    // int8
    {
        const int32_t nblocks = n / kKvQuantBlock;
        std::vector<int8_t> q(static_cast<size_t>(n + nblocks * 2));
        std::vector<float> back(static_cast<size_t>(n), 0.0f);
        quantize_i8_blocks(x.data(), q.data(), n);
        dequantize_i8_blocks(q.data(), back.data(), n);
        float max_err = 0.0f;
        for (int32_t i = 0; i < n; ++i) {
            max_err = std::max(max_err,
                               std::fabs(back[static_cast<size_t>(i)] -
                                         x[static_cast<size_t>(i)]));
        }
        // int8 每块 32 个共用一个 scale，误差应小于 1/127 量级
        check(max_err < 0.02f,
              "int8 KV 量化误差过大: " + std::to_string(max_err));
    }

    // int4
    {
        const int32_t nblocks = n / kKvQuantBlock;
        std::vector<uint8_t> q(static_cast<size_t>(n / 2 + nblocks * 2));
        std::vector<float> back(static_cast<size_t>(n), 0.0f);
        quantize_i4_blocks(x.data(), q.data(), n);
        dequantize_i4_blocks(q.data(), back.data(), n);
        float max_err = 0.0f;
        for (int32_t i = 0; i < n; ++i) {
            max_err = std::max(max_err,
                               std::fabs(back[static_cast<size_t>(i)] -
                                         x[static_cast<size_t>(i)]));
        }
        // int4 只有 15 档，误差应在 1/7 量级
        check(max_err < 0.16f,
              "int4 KV 量化误差过大: " + std::to_string(max_err));
    }
}

// ---- RoPE ----
void test_rope() {
    const int32_t head_dim = 64;
    const int32_t rot_dim = 64;
    std::vector<float> v(head_dim, 0.0f);
    v[0] = 1.0f;

    // pos=0 时角度为 0，应不变
    std::vector<float> a = v;
    rope_inplace(a.data(), head_dim, rot_dim, 0, 10000.0f);
    check(near(a[0], 1.0f, 1e-6f) && near(a[32], 0.0f, 1e-6f),
          "RoPE 在 pos=0 时应为恒等");

    // 非零位置应旋转：模长保持（旋转不改变向量长度）
    std::vector<float> b = v;
    rope_inplace(b.data(), head_dim, rot_dim, 100, 10000.0f);
    const float len_before = std::sqrt(v[0] * v[0] + v[32] * v[32]);
    const float len_after = std::sqrt(b[0] * b[0] + b[32] * b[32]);
    check(near(len_after, len_before, 1e-5f), "RoPE 改变了向量模长");
    check(std::fabs(b[0] - 1.0f) > 1e-3f, "RoPE 在 pos=100 时未发生旋转");
}

// ---- MoE 路由 ----
void test_moe() {
    // sqrtsoftplus 基本性质
    check(near(sqrtsoftplus(0.0f), std::sqrt(std::log(2.0f)), 1e-5f),
          "sqrtsoftplus(0) 应为 sqrt(ln2)");
    check(sqrtsoftplus(10.0f) > sqrtsoftplus(0.0f), "sqrtsoftplus 应单调递增");
    check(std::isfinite(sqrtsoftplus(1000.0f)), "sqrtsoftplus 大值应有限");
    check(std::isfinite(sqrtsoftplus(-1000.0f)), "sqrtsoftplus 小值应有限");

    // 路由：384 选 6
    const int32_t n_exp = 384;
    std::vector<float> logits(static_cast<size_t>(n_exp), 0.0f);
    // 让 5,10,15,20,25,30 明显更大
    for (int32_t i : {5, 10, 15, 20, 25, 30}) {
        logits[static_cast<size_t>(i)] = 5.0f;
    }

    RouteResult r = route_token(logits.data(), n_exp, nullptr, 6, 1.5f, true);
    check(static_cast<int32_t>(r.experts.size()) == 6, "应选出 6 个专家");

    bool all_expected = true;
    for (int32_t e : r.experts) {
        if (e != 5 && e != 10 && e != 15 && e != 20 && e != 25 && e != 30)
            all_expected = false;
    }
    check(all_expected, "选出的专家不是预期的高分组");

    // 权重归一化后乘 scaling=1.5，总和应为 1.5
    double sum = 0;
    for (float w : r.weights) sum += w;
    check(std::fabs(sum - 1.5) < 1e-4, "权重和应为 routed_scaling_factor=1.5");

    // 降序
    bool desc = true;
    for (size_t i = 1; i < r.weights.size(); ++i)
        if (r.weights[i] > r.weights[i - 1]) desc = false;
    check(desc, "权重未按降序排列");

    // noaux_tc：偏置只影响选择，不影响权重
    {
        std::vector<float> bias(static_cast<size_t>(n_exp), 0.0f);
        bias[100] = 100.0f;   // 把 100 强行顶上去
        RouteResult r2 = route_token(logits.data(), n_exp, bias.data(), 6,
                                     1.5f, true);
        bool has100 = false;
        for (int32_t e : r2.experts) if (e == 100) has100 = true;
        check(has100, "偏置未影响 top-k 选择");

        // 100 的原始 logit 是 0，score=sqrtsoftplus(0)≈0.833，
        // 而高分组 score=sqrtsoftplus(5)≈2.238。
        //
        // 注意 r2.experts 按「选择分 sel」降序，而 sel 含偏置，
        // 所以 100 排第一位 —— 不能拿 weights[0] 当参照。
        // 正确做法：找一个高分组专家（5/10/15/20/25/30）的权重来比。
        float high_w = -1.0f;
        float w100 = -1.0f;
        for (size_t i = 0; i < r2.experts.size(); ++i) {
            const int32_t e = r2.experts[i];
            if (e == 5 || e == 10 || e == 15 || e == 20 || e == 25 || e == 30) {
                if (high_w < 0.0f) high_w = r2.weights[i];
            }
            if (e == 100) w100 = r2.weights[i];
        }
        check(w100 > 0.0f, "偏置未让 100 进入候选");
        if (w100 > 0.0f && high_w > 0.0f) {
            // 期望 w100 ≈ 0.37 × high_w（按 score 比 0.833/2.238）
            const float ratio = w100 / high_w;
            check(ratio > 0.30f && ratio < 0.45f,
                  "偏置权重比应约 0.37，实际 " + std::to_string(ratio));
        }
    }

    // gate_temp：官方 scores = linear(x,w) / gate_temp
    //
    // 注意：测试数据必须让 top-6 内部的分数**有差异**，否则归一化后
    // 每个都是 1/6，与 temp 无关，测不出任何东西。之前就踩过这个坑。
    {
        std::vector<float> spread(static_cast<size_t>(n_exp), 0.0f);
        const float vals[6] = {9.0f, 7.0f, 5.0f, 3.0f, 1.0f, -1.0f};
        for (int i = 0; i < 6; ++i) {
            spread[static_cast<size_t>(i)] = vals[i];
        }

        RouteConfig cfg1;
        cfg1.gate_temp = 1.0f;
        RouteConfig cfg2;
        cfg2.gate_temp = 2.0f;

        RouteResult a = route_token(spread.data(), n_exp, nullptr, cfg1);
        RouteResult b = route_token(spread.data(), n_exp, nullptr, cfg2);

        check(a.experts == b.experts, "gate_temp 不应改变选中的专家");

        // sqrtsoftplus 是次线性的：除以 temp 会压缩高低分差距，
        // 归一化后分布更均匀 -> 最大权重变小
        check(b.weights[0] < a.weights[0],
              "gate_temp=2 应让权重更均匀（最大权重变小），实际 " +
                  std::to_string(a.weights[0]) + " vs " +
                  std::to_string(b.weights[0]));

        // 最低权重应上升
        check(b.weights.back() > a.weights.back(),
              "gate_temp=2 应抬高低分专家的权重");
    }
}

// ---- 采样 ----
void test_sampling() {
    const int32_t n = 5;
    std::vector<float> logits = {0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
    check(argmax(logits.data(), n) == 2, "argmax 应返回 2");

    // temp=0 应等价贪心
    SampleConfig cfg;
    cfg.temperature = 0.0f;
    Rng rng(1);
    for (int i = 0; i < 20; ++i) {
        check(sample(logits.data(), n, cfg, rng) == 2,
              "temp=0 应恒返回 argmax");
    }

    // top_k=1 也等价贪心
    cfg.temperature = 1.0f;
    cfg.top_k = 1;
    Rng rng2(1);
    check(sample(logits.data(), n, cfg, rng2) == 2, "top_k=1 应返回 argmax");

    // 均匀分布采样：各 token 都应出现过
    std::vector<float> flat(static_cast<size_t>(n), 0.0f);
    SampleConfig c2;
    Rng rng3(12345);
    int cnt[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 5000; ++i) {
        const int32_t t = sample(flat.data(), n, c2, rng3);
        if (t >= 0 && t < 5) ++cnt[t];
    }
    bool all_seen = true;
    for (int i = 0; i < 5; ++i) if (cnt[i] < 500) all_seen = false;
    check(all_seen, "均匀分布下各 token 应大致均匀出现");

    // top_p=0.5 应只在最高概率集合里选
    SampleConfig c3;
    c3.top_p = 0.5f;
    std::vector<float> l2 = {0.0f, 0.0f, 5.0f, 0.0f, 0.0f};
    Rng rng4(7);
    int wrong = 0;
    for (int i = 0; i < 200; ++i) {
        if (sample(l2.data(), n, c3, rng4) != 2) ++wrong;
    }
    check(wrong == 0, "top_p 未正确限制候选集");
}

// ---- engram ----
void test_engram() {
    // 造 1000 行假数据，每行 144 B，内容 = 行号
    constexpr int64_t kRows = 1000;
    std::vector<uint8_t> fake(static_cast<size_t>(kRows * kEngramRowBytes));
    for (int64_t r = 0; r < kRows; ++r) {
        std::memset(fake.data() + r * kEngramRowBytes,
                    static_cast<int>(r & 0xFF), kEngramRowBytes);
    }

    EngramCache cache;
    std::string err;
    // 容量 16 行，强制淘汰
    check(cache.attach(fake.data(), kRows, 16 * kEngramRowBytes, &err),
          "engram attach 失败: " + err);

    // 取第 7 行
    const uint8_t* p = cache.row(7);
    check(p != nullptr && p[0] == 7, "engram 行内容不符");
    check(cache.stats().misses == 1, "首次访问应记为未命中");

    // 再取一次应命中
    const uint8_t* q = cache.row(7);
    check(q != nullptr && q[0] == 7, "engram 二次访问内容不符");
    check(cache.stats().hits == 1, "二次访问应命中");

    // 越界
    check(cache.row(-1) == nullptr, "负数行号应返回 nullptr");
    check(cache.row(kRows) == nullptr, "越界行号应返回 nullptr");

    // 填满容量后应发生淘汰
    const int64_t before = cache.stats().evictions;
    for (int64_t r = 100; r < 140; ++r) (void)cache.row(r);
    check(cache.stats().evictions > before, "超过容量应触发淘汰");
    check(cache.resident_bytes() <= 16 * kEngramRowBytes,
          "驻留字节超过容量上限");
}

// ---- IQ4_NL 反量化 ----
void test_iq4nl() {
    // 一个块：d=1.0(fp16 0x3C00)，16 字节索引全 0 -> 全是 kIQ4NLValues[0] = -127
    std::vector<uint8_t> blk(static_cast<size_t>(kIQ4NLBlockBytes), 0);
    blk[0] = 0x00;
    blk[1] = 0x3C;   // fp16 1.0 的小端表示
    for (int i = 2; i < kIQ4NLBlockBytes; ++i) blk[static_cast<size_t>(i)] = 0;

    std::vector<float> out(kIQ4NLBlockElems, 0.0f);
    dequant_iq4nl_row(blk.data(), out.data(), kIQ4NLBlockElems);

    bool all_min = true;
    for (float v : out) if (!near(v, -127.0f, 1e-5f)) all_min = false;
    check(all_min, "IQ4_NL 索引全 0 应解出 -127");
}

// ---- tokenizer 表 ----
void test_tokenizer_tables() {
    const auto& b2u = gpt2_byte_to_unicode();
    const auto& u2b = gpt2_unicode_to_byte();
    check(b2u.size() == 256, "byte_to_unicode 应有 256 项");
    check(u2b.size() == 256, "unicode_to_byte 应有 256 项");

    // 空格 0x20 不在 GPT-2 的可打印区间（从 '!' 0x21 开始），
    // 应映射到 256 之后的区段，即 U+0120 'Ġ'
    check(b2u[0x20] == "\xC4\xA0", "空格应映射为 Ġ (U+0120)");
    // '!' 是可打印边界，映射到自己
    check(b2u[0x21] == "!", "叹号应映射到自己");
    // 换行 0x0A 不可打印，应映射到 Ċ (U+010A)
    check(b2u[0x0A] == "\xC4\x8A", "换行应映射为 Ċ (U+010A)");

    // 双向一致
    bool round_trip = true;
    for (int b = 0; b < 256; ++b) {
        auto it = u2b.find(b2u[static_cast<size_t>(b)]);
        if (it == u2b.end() || it->second != b) round_trip = false;
    }
    check(round_trip, "byte<->unicode 映射不互逆");
}

}  // namespace

int main() {
    std::printf("=== 算子 / 路由 / 采样 / engram 自检 ===\n\n");

    std::printf("[rms_norm]\n");   test_rms_norm();
    std::printf("[softmax]\n");    test_softmax();
    std::printf("[swiglu]\n");     test_swiglu();
    std::printf("[matvec]\n");     test_matvec();
    std::printf("[kv quant]\n");   test_kv_quant();
    std::printf("[rope]\n");       test_rope();
    std::printf("[moe]\n");        test_moe();
    std::printf("[sampling]\n");   test_sampling();
    std::printf("[engram]\n");     test_engram();
    std::printf("[iq4_nl]\n");     test_iq4nl();
    std::printf("[tokenizer]\n");  test_tokenizer_tables();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
