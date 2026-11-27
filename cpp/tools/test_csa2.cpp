// ============================================================================
// test_csa2.cpp —— CSA2 自检
//
// 期望值由 csa2_ref.py 生成（纯 Python 复刻官方 model.py / kernel.py）。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "csa2.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

// ==== 由 csa2_ref.py 生成 ====
static const float kCandLogits[96] = {
    -1.585843843f, 0.301579168f, -0.692348197f, 1.971465184f,
    -1.341305919f, 0.850171698f, -0.071619683f, 0.746583675f,
    0.450028126f, -1.084889898f, -1.392953482f, 0.813521197f,
    0.837832566f, -0.196976689f, -0.344571097f, -1.160390286f,
    -0.467278856f, -3.971551838f, 0.452340331f, 1.608978146f,
    -1.540726407f, 0.308651764f, 0.392891138f, -0.408467973f,
    0.239845975f, 1.002110776f, 0.865378554f, 0.333134458f,
    -0.445824482f, 0.257755590f, -0.069225011f, -1.694994194f,
    -0.710311050f, 0.585323460f, 0.318775587f, 1.005707345f,
    -0.281459392f, 0.634446854f, 0.486510100f, -0.532643459f,
    0.691398147f, 0.179777966f, 1.987875758f, 0.243780806f,
    0.488163717f, -0.728518837f, 1.750646740f, -0.445435051f,
    -0.428728510f, 0.232028228f, 0.812287916f, -1.098429934f,
    0.396414499f, 3.236401836f, -0.447857015f, 0.503445268f,
    -1.901503526f, 0.079595539f, 0.624191427f, 0.768148623f,
    -1.236548714f, 2.024719153f, 1.118390320f, -0.005866727f,
    0.744586298f, 1.350684662f, 0.577530989f, -0.687628996f,
    0.407390344f, 1.467791583f, 1.572472391f, 1.112411747f,
    0.571269248f, 0.015498718f, -0.265585429f, -0.889892593f,
    1.571673855f, 0.882630875f, 0.074813074f, 1.109546399f,
    -0.104146138f, 1.213491758f, -2.461135397f, 1.046406928f,
    0.116319136f, 0.365287720f, -0.174987664f, 0.511082500f,
    -0.399988419f, -0.644551160f, 0.566772943f, 0.415121336f,
    0.333433562f, 0.934251780f, -0.707533935f, -0.068083918f
};
static const int32_t kCandLens[3] = {32, 17, 9};
static const uint8_t kExpectCand[96] = {
    1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
};

static const float kSaQ[16] = {
    0.079946327f, -0.400642544f, 0.908777116f, -0.937873709f,
    -0.531314102f, 0.031565041f, 0.263423487f, -0.834508469f,
    0.533134613f, -1.856403133f, 2.634591828f, 1.849475702f,
    0.297728738f, 0.725255094f, -1.404231180f, -0.670927444f
};
static const float kSaKv[24] = {
    -0.047981224f, 2.060736218f, 0.714164914f, -0.065112809f,
    -0.267696201f, -0.289766391f, 0.661093841f, 0.098355138f,
    1.156923647f, -0.220924306f, 0.584184529f, 1.380879704f,
    1.059711340f, 1.789718672f, -2.149444999f, -0.724911814f,
    -1.509239591f, 0.325024730f, -0.018336543f, -0.526794195f,
    -0.637282468f, -0.919055572f, -0.005551429f, -0.746056731f
};
static const float kSaSink[2] = {0.735586962f, 0.619376548f};
static const int32_t kSaIdxs[8] = {0, 2, 4, -1, 1, 3, -1, -1};
static const float kExpectSaOut[16] = {
    -0.177936656f, 0.437173366f, 0.222371436f, 0.077679894f,
    -0.440694765f, 0.550012257f, 0.199883633f, -0.083251213f,
    -0.160039267f, -0.172309957f, 0.395899880f, 0.058318216f,
    0.885478347f, 1.501041303f, -1.791982760f, -0.608638789f
};

// ---- select_candidate_blocks ----
void test_candidate_blocks() {
    std::vector<uint8_t> mask;
    select_candidate_blocks(kCandLogits, kCandLens, 3, 32, 2, 8, &mask);

    check(mask.size() == 96, "掩码大小应为 96");
    for (int i = 0; i < 96; ++i) {
        check(mask[static_cast<size_t>(i)] == kExpectCand[i],
              "候选掩码[" + std::to_string(i) + "] = " +
                  std::to_string(mask[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kExpectCand[i]));
    }

    // 每行保留 16 个位置（2 块 × 8）
    for (int q = 0; q < 3; ++q) {
        int cnt = 0;
        for (int p = 0; p < 32; ++p)
            cnt += mask[static_cast<size_t>(q * 32 + p)];
        check(cnt == 16, "q" + std::to_string(q) + " 应保留 16 个位置，实际 " +
                             std::to_string(cnt));
    }
}

// ---- sparse_attn ----
void test_sparse_attn() {
    constexpr int32_t nq = 2, h = 2, d = 4, nkv = 6, topk = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    std::vector<float> out(static_cast<size_t>(nq * h * d), 0.0f);
    sparse_attn(kSaQ, kSaKv, kSaSink, kSaIdxs, nq, nkv, h, d, topk, scale,
                out.data());

    for (int i = 0; i < nq * h * d; ++i) {
        check(near(out[static_cast<size_t>(i)], kExpectSaOut[i], 1e-4f),
              "sparse_attn 输出[" + std::to_string(i) + "] = " +
                  std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kExpectSaOut[i]));
    }
}

// ---- 全无效索引应输出零 ----
void test_all_invalid() {
    constexpr int32_t nq = 2, h = 2, d = 4, nkv = 6, topk = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<int32_t> idx(static_cast<size_t>(nq * topk), -1);
    std::vector<float> out(static_cast<size_t>(nq * h * d), 1.0f);

    sparse_attn(kSaQ, kSaKv, kSaSink, idx.data(), nq, nkv, h, d, topk, scale,
                out.data());

    // kernel.py 用 -1e30 而非 -inf，此时 exp(sink - (-1e30)) 溢出为 inf，
    // acc/inf = 0，输出全零。这与训练 kernel 的约定一致。
    bool all_zero = true;
    bool all_finite = true;
    for (float v : out) {
        if (std::fabs(v) > 1e-9f) all_zero = false;
        if (!std::isfinite(v)) all_finite = false;
    }
    check(all_zero, "全无效索引时输出应为零");
    check(all_finite, "全无效索引时输出不应含 inf/NaN");
}

// ---- window_topk_idxs ----
void test_window_idxs() {
    std::vector<int32_t> idx;
    int32_t width = 0;

    // win=4 seqlen=8 start=0（prefill）
    window_topk_idxs(4, 8, 0, &idx, &width);
    check(width == 4, "prefill width 应为 4");
    check(idx.size() == 32, "prefill 应有 8x4 项");
    // 第 0 行：[0,-1,-1,-1]
    check(idx[0] == 0 && idx[1] == -1 && idx[2] == -1 && idx[3] == -1,
          "prefill 第 0 行应为 [0,-1,-1,-1]");
    // 第 4 行：[1,2,3,4]
    check(idx[16] == 1 && idx[17] == 2 && idx[18] == 3 && idx[19] == 4,
          "prefill 第 4 行应为 [1,2,3,4]");
    // 第 7 行：[4,5,6,7]
    check(idx[28] == 4 && idx[29] == 5 && idx[30] == 6 && idx[31] == 7,
          "prefill 第 7 行应为 [4,5,6,7]");

    // win=4 seqlen=3 start=0
    window_topk_idxs(4, 3, 0, &idx, &width);
    check(width == 3, "seqlen<win 时 width 应为 3");
    check(idx[0] == 0 && idx[1] == -1 && idx[2] == -1, "第 0 行应为 [0,-1,-1]");
    check(idx[6] == 0 && idx[7] == 1 && idx[8] == 2, "第 2 行应为 [0,1,2]");

    // win=4 start=6（decode），参考行 [3,0,1,2]
    window_topk_idxs(4, 0, 6, &idx, &width);
    check(width == 4, "decode width 应为 4");
    check(idx.size() == 4, "decode 应只有一行");
    check(idx[0] == 3 && idx[1] == 0 && idx[2] == 1 && idx[3] == 2,
          "decode 环序应为 [3,0,1,2]，实际 [" + std::to_string(idx[0]) + "," +
              std::to_string(idx[1]) + "," + std::to_string(idx[2]) + "," +
              std::to_string(idx[3]) + "]");
}

// ---- indexer ----
void test_indexer() {
    // 单头、单维，手算简单情形
    constexpr int32_t nq = 1, npos = 3, nh = 1, hd = 2;
    std::vector<float> q = {1.0f, 0.0f};
    std::vector<float> k = {1.0f, 0.0f,   // 位置0: dot=1
                            -2.0f, 0.0f,  // 位置1: dot=-2 -> relu=0
                            3.0f, 0.0f};  // 位置2: dot=3
    std::vector<float> w = {0.5f};
    std::vector<float> sc(static_cast<size_t>(npos), 0.0f);

    indexer_scores(q.data(), k.data(), w.data(), nq, npos, nh, hd, 1.0f,
                   sc.data());

    check(near(sc[0], 0.5f), "位置0 分数应为 1*0.5=0.5，实际 " +
                                 std::to_string(sc[0]));
    check(near(sc[1], 0.0f), "位置1 的 dot<0，relu 后应为 0，实际 " +
                                 std::to_string(sc[1]));
    check(near(sc[2], 1.5f), "位置2 分数应为 3*0.5=1.5，实际 " +
                                 std::to_string(sc[2]));

    // topk：取 2 个，按位置升序
    std::vector<int32_t> idx;
    int32_t width = 0;
    indexer_topk(sc.data(), nq, npos, 2, /*compress_len=*/3, /*offset=*/0,
                 &idx, &width);
    check(width == 2, "topk 宽度应为 2");
    // 分数 1.5(pos2) 和 0.5(pos0) 最高，按位置升序 -> [0, 2]
    check(idx[0] == 0 && idx[1] == 2,
          "topk 应为 [0,2]（按位置升序），实际 [" +
              std::to_string(idx[0]) + "," + std::to_string(idx[1]) + "]");

    // compress_len 截断：只看得到位置 0
    indexer_topk(sc.data(), nq, npos, 2, /*compress_len=*/1, 0, &idx, &width);
    check(idx[0] == 0 && idx[1] == -1,
          "compress_len=1 时不可达位置应为 -1");

    // offset 生效
    indexer_topk(sc.data(), nq, npos, 2, 3, /*offset=*/128, &idx, &width);
    check(idx[0] == 128 && idx[1] == 130,
          "offset=128 时应加在有效索引上");
}

}  // namespace

int main() {
    std::printf("=== CSA2 自检 ===\n\n");

    std::printf("[select_candidate_blocks]\n"); test_candidate_blocks();
    std::printf("[sparse_attn]\n");             test_sparse_attn();
    std::printf("[all invalid idxs]\n");        test_all_invalid();
    std::printf("[window_topk_idxs]\n");        test_window_idxs();
    std::printf("[indexer]\n");                 test_indexer();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
