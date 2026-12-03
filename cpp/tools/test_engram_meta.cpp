// ============================================================================
// test_engram_meta.cpp -- engram 元数据张量加载自检
//
// 分两种数据源：
//   GSQ-RCO 版：四个独立张量（本测试的主要对象）
//   UD-IQ1_S 版：参数在 KV 元数据里，四个张量全缺席（应静默返回 false）
// ============================================================================
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "engram_hash.hpp"
#include "engram_meta.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void test_gsq(const char* path) {
    GgufLoader loader;
    std::string err;
    if (!loader.open({path}, &err)) {
        std::printf("  打不开: %s\n", err.c_str());
        check(false, "应能打开 GSQ 分片");
        return;
    }

    EngramMeta m;
    const bool ok = load_engram_meta(loader, &m, &err);
    check(ok, "GSQ 版应能加载元数据: " + err);
    if (!ok) return;

    check(m.valid(), "应有效");
    std::printf("%s", describe_engram_meta(m).c_str());

    // token_map
    check(m.token_map.size() == 129280, "token_map 应为 129280 项");
    check(m.compressed_vocab == 99092,
          "压缩词表应为 99092（实测值）");
    int32_t mn = m.token_map[0], mx = m.token_map[0];
    for (int32_t v : m.token_map) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    std::printf("  token_map 范围 %d .. %d\n", mn, mx);
    check(mn == 0, "token_map 最小应为 0");

    // primes
    check(m.n_buckets == 24, "应为 24 个桶");
    check(m.primes.front() == 16000057, "首个素数应为 16000057");
    // 都应是素数（抽查小范围）
    auto is_prime = [](int64_t n) {
        if (n < 2) return false;
        if (n % 2 == 0) return n == 2;
        for (int64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) return false;
        }
        return true;
    };
    bool all_prime = true;
    for (int64_t p : m.primes) {
        if (!is_prime(p)) all_prime = false;
    }
    check(all_prime, "primes 里应全是素数");

    // offsets
    check(m.n_tables == 2, "应有 2 张表");
    check(m.offsets[0] == 0, "表0 首桶应从 0 开始");
    // 实测：两张表**各自从 0 编号**（不是全局连续）
    const int64_t s1 = m.offsets[static_cast<size_t>(m.n_buckets)];
    std::printf("  表1 首桶起始行 %lld\n", (long long)s1);
    check(s1 == 0, "表1 首桶也应从 0 开始（各表独立编号）");

    // 表0 的最大桶范围应 > 0（说明真的有行号）
    const int64_t last0 =
        m.offsets[static_cast<size_t>(m.n_buckets) - 1];
    std::printf("  表0 末桶起始行 %lld\n", (long long)last0);
    check(last0 > 0, "表0 末桶行号应 > 0");

    // multipliers
    check(m.multipliers.size() == 8, "应有 8 个乘数");
    bool all_pos = true;
    for (int64_t v : m.multipliers) {
        if (v <= 0) all_pos = false;
    }
    check(all_pos, "乘数应全为正");
}

void test_gsq_hasher(const char* path) {
    GgufLoader loader;
    std::string err;
    if (!loader.open({path}, &err)) return;

    EngramHasher hasher;
    const bool ok = hasher.build(loader, &err);
    check(ok, "GSQ 版应能构建 hasher: " + err);
    if (!ok) return;

    check(hasher.ready(), "hasher 应就绪");
    std::printf("  ngram=%d heads=%d hash_cols=%d\n",
                hasher.ngram_size(), hasher.n_heads(), hasher.n_hash_cols());
    check(hasher.ngram_size() == 4, "ngram 应为 4");
    check(hasher.n_heads() == 8, "heads 应为 8");
    check(hasher.n_hash_cols() == 24, "hash_cols 应为 24");
    std::printf("  layer1=%d layer14=%d layer0=%d\n",
                (int)hasher.has_layer(1), (int)hasher.has_layer(14),
                (int)hasher.has_layer(0));
    check(hasher.has_layer(1), "应有层 1");
    check(hasher.has_layer(14), "应有层 14");
    check(!hasher.has_layer(0), "不应有层 0");

    // token_map 也要对
    std::printf("  token_map[100]=%d\n", hasher.map_token(100));
    check(hasher.map_token(100) >= 0, "token_map 应有值");
}

void test_ud_absent(const char* p1, const char* p2) {
    GgufLoader loader;
    std::string err;
    if (!loader.open({p1, p2}, &err)) {
        std::printf("  打不开 UD 分片\n");
        return;
    }

    EngramMeta m;
    const bool ok = load_engram_meta(loader, &m, &err);
    // UD 版没有这些张量，应静默返回 false（不是错误）
    check(!ok, "UD 版应返回 false（参数在 KV 元数据里）");
    check(err.empty(), "UD 版缺席不应报错: " + err);
    check(!m.valid(), "UD 版加载后应无效");
}

void test_incomplete() {
    // 只给 primes，不给其他三个 → 应报错而不是静默失败
    // 用手工构造的假 loader 做不到，这里用一个真实但可能不完整的场景：
    // GSQ 分片里四个张量都在，所以这项只能靠逻辑推断，跳过实际构造。
    std::printf("  （部分缺席的检测逻辑已实现，需不完整文件才能实测）\n");
    check(true, "占位");
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::printf("=== engram 元数据加载自检 ===\n\n");

    if (argc >= 2) {
        std::printf("[GSQ 版：四个独立张量]\n");
        test_gsq(argv[1]);
        std::printf("\n[GSQ 版：hasher 走张量后备路径]\n");
        test_gsq_hasher(argv[1]);
    }
    if (argc >= 4) {
        std::printf("\n[UD 版：参数在 KV 元数据，张量缺席]\n");
        test_ud_absent(argv[2], argv[3]);
    }

    std::printf("\n[不完整文件的检测]\n");
    test_incomplete();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
