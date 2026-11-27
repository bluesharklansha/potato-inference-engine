// ============================================================================
// test_pipeline.cpp —— 层角色推导与 pre_mix 自检
//
// 参数全部来自 inference/config.json 的真实值。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "csa2.hpp"
#include "layer_pipeline.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

// ==== 真实 config 值 ====
// compress_ratios 有 43 项（40 层 + 3 个 MTP 层）
static const int32_t kRatios[43] = {
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0
};
static const int32_t kKvSrc[4] = {2, 8, 14, 20};
static const int32_t kIdxSrc[8] = {2, 8, 14, 20, 24, 28, 32, 36};
static const int32_t kEngram[2] = {1, 14};
static const int32_t kMtpTgt[3] = {37, 38, 39};
static constexpr int32_t kCandSrc = 20;

std::vector<LayerRole> make_roles() {
    return build_layer_roles(
        40, kRatios, 43,
        kKvSrc, 4,
        kIdxSrc, 8,
        kCandSrc,
        kEngram, 2,
        kMtpTgt, 3);
}

void test_ratios() {
    auto r = make_roles();
    check(r.size() == 40, "应有 40 层");

    // 层 0-1：ratio 0（纯滑窗）
    check(r[0].compress_ratio == 0, "layer 0 ratio 应为 0");
    check(r[1].compress_ratio == 0, "layer 1 ratio 应为 0");
    // 层 2-19：ratio 2
    check(r[2].compress_ratio == 2, "layer 2 ratio 应为 2");
    check(r[19].compress_ratio == 2, "layer 19 ratio 应为 2");
    // 层 20-39：ratio 1
    check(r[20].compress_ratio == 1, "layer 20 ratio 应为 1");
    check(r[39].compress_ratio == 1, "layer 39 ratio 应为 1");

    // 统计各 ratio 的层数
    int c0 = 0, c1 = 0, c2 = 0;
    for (const auto& x : r) {
        if (x.compress_ratio == 0) ++c0;
        else if (x.compress_ratio == 1) ++c1;
        else if (x.compress_ratio == 2) ++c2;
    }
    check(c0 == 2, "ratio=0 应有 2 层，实际 " + std::to_string(c0));
    check(c2 == 18, "ratio=2 应有 18 层，实际 " + std::to_string(c2));
    check(c1 == 20, "ratio=1 应有 20 层，实际 " + std::to_string(c1));
}

void test_sources() {
    auto r = make_roles();

    // kv_source：2/8/14/20
    int kv = 0;
    for (const auto& x : r) if (x.is_kv_source) ++kv;
    check(kv == 4, "kv_source 应有 4 层");
    for (int32_t l : kKvSrc) {
        check(r[static_cast<size_t>(l)].is_kv_source,
              "layer " + std::to_string(l) + " 应为 kv_source");
    }
    check(!r[0].is_kv_source, "layer 0 不应是 kv_source");
    check(!r[3].is_kv_source, "layer 3 不应是 kv_source");

    // index_source：2/8/14/20/24/28/32/36
    int idx = 0;
    for (const auto& x : r) if (x.is_index_source) ++idx;
    check(idx == 8, "index_source 应有 8 层");
    for (int32_t l : kIdxSrc) {
        check(r[static_cast<size_t>(l)].is_index_source,
              "layer " + std::to_string(l) + " 应为 index_source");
    }

    // candidate_source：只有 20
    int cand = 0;
    for (const auto& x : r) if (x.is_candidate_source) ++cand;
    check(cand == 1, "candidate_source 应只有 1 层");
    check(r[20].is_candidate_source, "layer 20 应为 candidate_source");
}

void test_uses_candidates() {
    auto r = make_roles();
    // 官方：uses_candidates = 0 <= candidate_source_layer < layer_id
    // cand_src=20，所以 layer > 20 的层才用候选池
    for (int32_t l = 0; l <= 20; ++l) {
        check(!r[static_cast<size_t>(l)].uses_candidates,
              "layer " + std::to_string(l) + " 不应 uses_candidates");
    }
    for (int32_t l = 21; l < 40; ++l) {
        check(r[static_cast<size_t>(l)].uses_candidates,
              "layer " + std::to_string(l) + " 应 uses_candidates");
    }
    // layer 20 自己是 source，不是 user
    check(!r[20].uses_candidates, "layer 20 是 source，不应 uses_candidates");
}

void test_engram_and_mtp() {
    auto r = make_roles();

    int eng = 0;
    for (const auto& x : r) if (x.has_engram) ++eng;
    check(eng == 2, "engram 层应有 2 个");
    check(r[1].has_engram, "layer 1 应有 engram");
    check(r[14].has_engram, "layer 14 应有 engram");
    check(!r[0].has_engram, "layer 0 不应有 engram");

    int mtp = 0;
    for (const auto& x : r) if (x.is_mtp_target) ++mtp;
    check(mtp == 3, "MTP 目标层应有 3 个");
    for (int32_t l : kMtpTgt) {
        check(r[static_cast<size_t>(l)].is_mtp_target,
              "layer " + std::to_string(l) + " 应为 MTP 目标");
    }
}

void test_pre_mix() {
    // make_identity_pre_mix 是 **one-hot**，不是平均
    float pm[4] = {0, 0, 0, 0};
    make_identity_pre_mix(pm, 4);
    check(pm[0] == 1.0f, "pre_mix[0] 应为 1");
    check(pm[1] == 0.0f && pm[2] == 0.0f && pm[3] == 0.0f,
          "pre_mix 其余应为 0（one-hot，不是均分）");

    // 和应为 1
    float sum = 0;
    for (int i = 0; i < 4; ++i) sum += pm[i];
    check(sum == 1.0f, "pre_mix 和应为 1，实际 " + std::to_string(sum));

    // hc_mult=2
    float pm2[2] = {9, 9};
    make_identity_pre_mix(pm2, 2);
    check(pm2[0] == 1.0f && pm2[1] == 0.0f, "hc_mult=2 时也应为 one-hot");
}

void test_layer_order_consistency() {
    auto r = make_roles();
    // 源层必须先于消费层出现，否则共享槽位读不到数据
    // kv_source 最大是 20，index_source 最大是 36
    int32_t max_kv = -1;
    for (const auto& x : r) if (x.is_kv_source) max_kv = std::max(max_kv, x.layer_id);
    check(max_kv == 20, "最后一个 kv_source 应是 20，实际 " + std::to_string(max_kv));

    int32_t max_idx = -1;
    for (const auto& x : r) if (x.is_index_source) max_idx = std::max(max_idx, x.layer_id);
    check(max_idx == 36, "最后一个 index_source 应是 36，实际 " + std::to_string(max_idx));

    // candidate_source 是 20，所有 uses_candidates 的层都 > 20
    bool order_ok = true;
    for (const auto& x : r) {
        if (x.uses_candidates && x.layer_id <= kCandSrc) order_ok = false;
    }
    check(order_ok, "uses_candidates 的层必须晚于 candidate_source");
}

}  // namespace

int main() {
    std::printf("=== 层角色与流水线自检 ===\n\n");

    std::printf("[ratios]\n");            test_ratios();
    std::printf("[sources]\n");           test_sources();
    std::printf("[uses_candidates]\n");   test_uses_candidates();
    std::printf("[engram & mtp]\n");      test_engram_and_mtp();
    std::printf("[pre_mix]\n");           test_pre_mix();
    std::printf("[order consistency]\n"); test_layer_order_consistency();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
