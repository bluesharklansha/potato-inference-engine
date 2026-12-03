// ============================================================================
// test_engram_hash.cpp —— Engram n-gram 哈希自检（真实 GGUF）
//
// 用法：dsv41_engram_test <part1.gguf>
//
// 这个测试**必须**走真实的 EngramHasher::build，不能自己复刻逻辑——
// 否则「测试通过」只是说明两段相同代码互相一致，没有验证价值。
//
// 期望值来自 engram_ref.py（纯 Python 复刻 inference/engram.py），
// 用真实 GGUF 元数据算出。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "engram_hash.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

// ==== layer 1 的期望哈希值（engram_ref.py 产出）====
static const int32_t kQt[4] = {74, 604, 10486, 2};

static const int64_t kHash_pos0[24] = {
    3989020LL, 19038837LL, 45135465LL, 61913933LL, 71102850LL, 95505005LL,
    99707086LL, 112292666LL, 137848244LL, 151005857LL, 169931958LL, 184697020LL,
    202312792LL, 211130386LL, 224368909LL, 250675925LL, 270288342LL, 272058306LL,
    288579295LL, 304842476LL, 321018987LL, 337284938LL, 355005607LL, 371750246LL
};
static const int64_t kHash_pos1[24] = {
    5068969LL, 17749016LL, 45092417LL, 55890908LL, 64262980LL, 93767051LL,
    100527746LL, 113526285LL, 139763550LL, 148201061LL, 169647884LL, 179188175LL,
    196356690LL, 213019686LL, 238112442LL, 241710231LL, 270780497LL, 285310357LL,
    294151519LL, 314592203LL, 333560096LL, 338022281LL, 366587888LL, 378773176LL
};
static const int64_t kHash_pos2[24] = {
    8381177LL, 23374702LL, 43797914LL, 48088672LL, 73544466LL, 93501702LL,
    103631300LL, 126742794LL, 140127294LL, 155236585LL, 160648122LL, 183530719LL,
    192433551LL, 214240716LL, 224645370LL, 244810420LL, 265600875LL, 287072569LL,
    292954394LL, 304234305LL, 333213599LL, 344869966LL, 354603658LL, 379939304LL
};
static const int64_t kHash_pos3[24] = {
    5957289LL, 24909227LL, 32459883LL, 60922233LL, 71806412LL, 86152107LL,
    101334563LL, 115650500LL, 133406398LL, 159302372LL, 172192424LL, 180067204LL,
    194145368LL, 217303455LL, 228188562LL, 242111308LL, 270645178LL, 274038110LL,
    300318135LL, 305485815LL, 324941654LL, 346140697LL, 363496308LL, 377763844LL
};

void test_build(const EngramHasher& h) {
    check(h.ready(), "hasher 应为 ready");
    check(h.ngram_size() == 4, "ngram_size 应为 4");
    check(h.n_heads() == 8, "n_heads 应为 8");
    check(h.n_hash_cols() == 24, "每位置应产出 24 个行号");

    check(h.has_layer(1), "layer 1 应参与 engram");
    check(h.has_layer(14), "layer 14 应参与 engram");
    check(!h.has_layer(0), "layer 0 不应参与 engram");
    check(!h.has_layer(20), "layer 20 不应参与 engram");

    std::printf("%s", h.describe().c_str());
}

void test_token_map(const EngramHasher& h) {
    // 真实映射（engram_ref.py 用真实 token_map 算出来的）
    check(h.map_token(0) == 0, "token 0 -> 0");
    check(h.map_token(1) == 1, "token 1 -> 1");
    check(h.map_token(2) == 2, "token 2 -> 2");
    check(h.map_token(100) == 74, "token 100 -> 74");
    check(h.map_token(1000) == 604, "token 1000 -> 604");
    check(h.map_token(50000) == 10486, "token 50000 -> 10486");
    check(h.map_token(129279) == 99091, "token 129279 -> 99091");

    // 越界应返回 pad
    check(h.map_token(-1) == h.pad_id(), "负数 token 应返回 pad");
    check(h.map_token(999999) == h.pad_id(), "越界 token 应返回 pad");

    // pad_id 本身
    check(h.pad_id() == 2, "pad_id 应为 2");
}

void test_hashes(const EngramHasher& h) {
    const int64_t* expect[4] = {kHash_pos0, kHash_pos1, kHash_pos2, kHash_pos3};

    std::vector<int64_t> out(24, 0);
    for (int32_t pos = 0; pos < 4; ++pos) {
        h.hash_at(kQt, pos, 1, out.data());
        for (int i = 0; i < 24; ++i) {
            check(out[static_cast<size_t>(i)] == expect[pos][i],
                  "layer1 pos" + std::to_string(pos) + " hash[" +
                      std::to_string(i) + "] = " +
                      std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                      std::to_string(expect[pos][i]));
        }
    }
}

void test_pos0_partial_block(const EngramHasher& h) {
    // 修正过的理解：pos=0 时 **只有 shift=0 是真实的**，
    // shift>=1 越界被阻断成 pad_id。
    // 所以 pos=0 的 tokens = [qt[0], pad, pad, pad]，
    // 哈希**确实依赖** qt[0] 的内容。
    //
    // 之前我把这里写成「pos=0 不依赖内容」，是错的。
    std::vector<int32_t> a = {74, 604, 10486, 2};
    std::vector<int32_t> b = {999, 888, 777, 666};

    std::vector<int64_t> ha(24, 0), hb(24, 0);
    h.hash_at(a.data(), 0, 1, ha.data());
    h.hash_at(b.data(), 0, 1, hb.data());

    check(ha != hb, "pos=0 的第一项未被阻断，哈希应依赖 qt[0]");

    // 但把 qt[0] 改成相同值后，结果必须相同（后面三项都是 pad）
    std::vector<int32_t> c = {74, 11111, 22222, 33333};
    std::vector<int64_t> hc(24, 0);
    h.hash_at(c.data(), 0, 1, hc.data());
    check(ha == hc, "pos=0 时只有 qt[0] 有效，其余应为 pad");

    // 与参考值一致
    bool match_ref = true;
    for (int i = 0; i < 24; ++i)
        if (ha[static_cast<size_t>(i)] != kHash_pos0[i]) match_ref = false;
    check(match_ref, "pos=0 与参考值不符");
}

void test_dead_blocks(const EngramHasher& h) {
    // DEAD 在 index 2，考察 pos=3 的 4-gram：
    //   shift=0 -> qt[3]  真实
    //   shift=1 -> qt[2]  DEAD  => 从这一项起全部阻断
    //   shift=2 -> qt[1]  阻断
    //   shift=3 -> qt[0]  阻断
    // 所以 tokens = [qt[3], pad, pad, pad]
    std::vector<int32_t> qt = {74, 604, EngramHasher::kDead, 2};

    std::vector<int64_t> got(24, 0);
    h.hash_at(qt.data(), 3, 1, got.data());

    // 等价情形：DEAD 阻断后 tokens 是 [2, pad, pad, pad]。
    // 用 pos=0 且 qt[0]=2 构造同样的 tokens（越界部分自然填 pad）。
    std::vector<int32_t> ref_seq = {2, 0, 0, 0};
    std::vector<int64_t> expect(24, 0);
    h.hash_at(ref_seq.data(), 0, 1, expect.data());
    check(got == expect,
          "DEAD 阻断后 tokens 应为 [2,pad,pad,pad]，"
          "应与 pos=0 的 [2,pad,pad,pad] 等价");

    // 反例：DEAD 出现在 pos 之前但超出 ngram 窗口时不应影响
    // qt={74,604,DEAD,2}，pos=1 只看到 qt[1],qt[0]，不含 DEAD
    std::vector<int64_t> p1(24, 0);
    h.hash_at(qt.data(), 1, 1, p1.data());
    std::vector<int32_t> no_dead = {74, 604, 0, 0};
    std::vector<int64_t> p1_ref(24, 0);
    h.hash_at(no_dead.data(), 1, 1, p1_ref.data());
    check(p1 == p1_ref, "pos=1 的 look-back 不含 DEAD，结果应与无 DEAD 一致");
}

void test_range(const EngramHasher& h) {
    // layer1 的表有 384006168 行，所有行号必须在其内
    std::vector<int64_t> out(24, 0);
    std::vector<int32_t> seq(64);
    for (int i = 0; i < 64; ++i) seq[static_cast<size_t>(i)] = (i * 37) % 99092;

    bool in_range = true;
    for (int32_t pos = 0; pos < 64; ++pos) {
        h.hash_at(seq.data(), pos, 1, out.data());
        for (int64_t v : out) {
            if (v < 0 || v >= 384006168LL) in_range = false;
        }
    }
    check(in_range, "layer1 行号越界");

    // layer14 的表从 384006168 开始，到 768022850 结束
    in_range = true;
    for (int32_t pos = 0; pos < 64; ++pos) {
        h.hash_at(seq.data(), pos, 14, out.data());
        for (int64_t v : out) {
            if (v < 384006168LL || v >= 768022850LL) in_range = false;
        }
    }
    check(in_range, "layer14 行号越界（应在 [384006168, 768022850)）");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part1.gguf>\n", argv[0]);
        return 2;
    }

    std::printf("=== Engram n-gram 哈希自检（真实 GGUF）===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1]}, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    EngramHasher hasher;
    if (!hasher.build(loader, &err)) {
        std::printf("构建失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("[build]\n");          test_build(hasher);
    std::printf("[token_map]\n");      test_token_map(hasher);
    std::printf("[hashes]\n");         test_hashes(hasher);
    std::printf("[pos0 partial block]\n"); test_pos0_partial_block(hasher);
    std::printf("[dead blocks]\n");    test_dead_blocks(hasher);
    std::printf("[range]\n");          test_range(hasher);

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
