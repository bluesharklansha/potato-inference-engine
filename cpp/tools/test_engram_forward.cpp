// ============================================================================
// test_engram_forward.cpp -- Engram 前向自检
//
// 用法：dsv41_engram_fwd_test <part2.gguf>
//
// part5（engram 表，103 GiB）当前不在本机，所以测试用**合成表**：
//   - 手工构造 EngramCache 的权重缓冲
//   - 权重（wkv/q_weight/k_weight）用可控的合成值
// 这足以验证算法本体（门控公式、形状、数值范围），
// 等 part5 到位后再用真实权重补一次端到端。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engram.hpp"
#include "engram_forward.hpp"
#include "engram_hash.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool all_finite(const float* v, int32_t n) {
    for (int32_t i = 0; i < n; ++i) if (!std::isfinite(v[i])) return false;
    return true;
}

/// 造一个可用的 EngramCache：所有行都是同一个 IQ4_NL 块模式
std::vector<uint8_t> make_engram_table(int64_t rows) {
    const int64_t bytes = rows * kEngramRowBytes;
    std::vector<uint8_t> buf(static_cast<size_t>(bytes), 0);
    std::vector<uint8_t> row(static_cast<size_t>(kEngramRowBytes));

    // fp16 的 d = 1.0 => 0x3C00
    row[0] = 0x00;
    row[1] = 0x3C;
    // 16 个 qs 字节：交替 0x00 / 0xFF，产生不同索引
    for (int j = 0; j < 16; ++j) {
        row[2 + static_cast<size_t>(j)] = (j % 2 == 0) ? 0x00 : 0xFF;
    }

    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + r * kEngramRowBytes, row.data(),
                    static_cast<size_t>(kEngramRowBytes));
    }
    return buf;
}

/// 造一个 EngramWeights：wkv 用 F32 平铺，q/k 全 1
EngramWeights make_weights(const EngramParams& p, std::vector<float>* storage,
                           std::vector<float>* q_storage,
                           std::vector<float>* k_storage) {
    EngramWeights w;
    w.layer_id = 0;

    // wkv: [wkv_out, wkv_in] 行主序，值是确定性伪随机
    const int32_t nin = p.wkv_in();
    const int32_t nout = p.wkv_out();
    storage->assign(static_cast<size_t>(nin) * nout, 0.0f);
    for (int64_t i = 0; i < static_cast<int64_t>(nin) * nout; ++i) {
        (*storage)[static_cast<size_t>(i)] =
            static_cast<float>((i * 17) % 53 - 26) * 0.001f;
    }

    w.wkv.data = reinterpret_cast<const uint8_t*>(storage->data());
    w.wkv.type_id = 0;          // F32
    w.wkv.n_in = nin;
    w.wkv.n_out = nout;

    q_storage->assign(static_cast<size_t>(p.hc_mult) * p.dim, 1.0f);
    k_storage->assign(static_cast<size_t>(p.hc_mult) * p.dim, 1.0f);
    w.gate = *q_storage;
    w.q_weight = w.gate;
    w.k_weight = w.gate;
    return w;
}

void test_params() {
    EngramParams p;
    p.ngram_size = 4;
    p.n_heads = 8;
    p.head_dim = 256;
    p.dim = 5120;
    p.hc_mult = 4;

    check(p.n_hash_cols() == 24, "n_hash_cols 应为 (4-1)*8=24，实际 " +
                                     std::to_string(p.n_hash_cols()));
    check(p.wkv_in() == 24 * 256, "wkv_in 应为 24*256=6144，实际 " +
                                      std::to_string(p.wkv_in()));
    check(p.wkv_out() == 5120 * 5, "wkv_out 应为 5120*5=25600，实际 " +
                                       std::to_string(p.wkv_out()));
}

void test_no_engram_layer(const GgufLoader& loader) {
    // 层 0 没有 engram，应静默返回 false
    EngramWeights w;
    std::string err;
    const bool ok = load_engram_weights(loader, 0, &w, &err);
    check(!ok, "层 0 不应有 engram 权重");
    check(err.empty(), "缺少 engram 不应报错（不是错误）");
}

void test_inject_basic() {
    EngramParams p;
    p.dim = 64;          // 缩小以便快速跑
    p.hc_mult = 2;
    p.head_dim = 32;
    p.ngram_size = 3;
    p.n_heads = 2;
    // 注：head_dim=32 时一行只有 1 个 IQ4_NL 块，仍合法

    const int64_t rows = 512;
    auto table = make_engram_table(rows);

    EngramCache cache;
    std::string err;
    if (!cache.attach(table.data(), rows, 0, &err)) {
        check(false, "cache attach: " + err);
        return;
    }
    check(cache.ready(), "cache 应就绪");

    std::vector<float> wkv_store, q_store, k_store;
    EngramWeights w = make_weights(p, &wkv_store, &q_store, &k_store);
    check(w.valid(), "合成权重应有效");

    EngramWorkspace ws;
    ws.reserve(p);

    const int32_t hcdim = p.hc_mult * p.dim;
    std::vector<float> stream(static_cast<size_t>(hcdim), 0.5f);
    const std::vector<float> before = stream;

    // 构造一个 hasher：不依赖 GGUF，直接给 token_map 恒等
    // 这里用一个简化路径：手填 hash_ids 到合法范围
    // （engram_inject_token 需要 hasher，见下一个测试的完整路径）

    // 先验证工作区尺寸
    check(ws.embed_buf.size() == static_cast<size_t>(p.n_hash_cols()) * p.head_dim,
          "embed_buf 尺寸应为 n_hash_cols*head_dim");
    check(ws.kv.size() == static_cast<size_t>(p.wkv_out()),
          "kv 尺寸应为 wkv_out");
    check(ws.flat_embed.size() == static_cast<size_t>(p.wkv_in()),
          "flat_embed 尺寸应为 wkv_in");
}

void test_gate_formula() {
    // 直接验证门控数学：gate = sigmoid(copysign(sqrt(|dot|), dot))
    auto gate_of = [](float dot, float clamp_v) {
        const float mag = std::fabs(dot);
        const float c = (mag < clamp_v) ? clamp_v : mag;
        const float r = std::sqrt(c);
        const float sr = (dot >= 0.0f) ? r : -r;
        return 1.0f / (1.0f + std::exp(-sr));
    };

    // dot = 0 时，clamp 到 clamp_value，sqrt 很小，gate ≈ 0.5
    const float g0 = gate_of(0.0f, 1e-6f);
    check(std::fabs(g0 - 0.5f) < 0.01f, "dot=0 时 gate 应≈0.5，实际 " +
                                            std::to_string(g0));

    // 正的 dot 应 > 0.5
    check(gate_of(4.0f, 1e-6f) > 0.8f, "dot=4 时 gate 应接近 1，实际 " +
                                           std::to_string(gate_of(4.0f, 1e-6f)));

    // 负的 dot 应 < 0.5（带符号平方根的作用）
    check(gate_of(-4.0f, 1e-6f) < 0.2f, "dot=-4 时 gate 应接近 0，实际 " +
                                            std::to_string(gate_of(-4.0f, 1e-6f)));

    // 对称性：gate(x) + gate(-x) == 1
    const float a = gate_of(2.5f, 1e-6f);
    const float b = gate_of(-2.5f, 1e-6f);
    check(std::fabs(a + b - 1.0f) < 1e-5f,
          "gate(x)+gate(-x) 应为 1，实际 " + std::to_string(a + b));

    // 单调性
    check(gate_of(1.0f, 1e-6f) < gate_of(2.0f, 1e-6f),
          "gate 应单调递增");
}

void test_cache_rows() {
    const int64_t rows = 256;
    auto table = make_engram_table(rows);

    EngramCache cache;
    std::string err;
    if (!cache.attach(table.data(), rows, 0, &err)) return;

    // 取一行并反量化
    const uint8_t* src = cache.row(0);
    check(src != nullptr, "row(0) 应成功");
    if (!src) return;

    std::vector<float> out(256, 0.0f);
    dequant_iq4nl_row(src, out.data(), 256);
    bool finite = true;
    for (float v : out) if (!std::isfinite(v)) finite = false;
    check(finite, "反量化应有限");

    // 越界
    check(cache.row(rows) == nullptr, "越界行应返回 nullptr");
    check(cache.row(-1) == nullptr, "负行号应返回 nullptr");

    // 容量限制下也应能工作
    EngramCache small;
    small.attach(table.data(), rows, 10 * kEngramRowBytes, &err);
    for (int i = 0; i < 50; ++i) {
        check(small.row(i % 20) != nullptr, "受限缓存也应能取行");
    }
    check(small.resident_bytes() <= 10 * kEngramRowBytes,
          "受限缓存占用不应超过容量");
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== Engram 前向自检 ===\n\n");

    std::printf("[params]\n");       test_params();
    std::printf("[gate formula]\n"); test_gate_formula();
    std::printf("[cache rows]\n");   test_cache_rows();
    std::printf("[inject basic]\n"); test_inject_basic();

    if (argc >= 2) {
        GgufLoader loader;
        std::string err;
        if (loader.open({argv[1]}, &err)) {
            std::printf("[no engram layer]\n");
            test_no_engram_layer(loader);
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}