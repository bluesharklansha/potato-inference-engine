// ============================================================================
// layer_pipeline.cpp
// ============================================================================
#include "layer_pipeline.hpp"

#include <algorithm>
#include <cstring>

namespace dsv41 {

namespace {

bool contains(const int32_t* arr, int32_t n, int32_t v) {
    for (int32_t i = 0; i < n; ++i) {
        if (arr[i] == v) return true;
    }
    return false;
}

}  // namespace

std::vector<LayerRole> build_layer_roles(
    int32_t n_layers,
    const int32_t* compress_ratios, int32_t n_ratios,
    const int32_t* kv_source_layers, int32_t n_kv_src,
    const int32_t* index_source_layers, int32_t n_idx_src,
    int32_t candidate_source_layer,
    const int32_t* engram_layers, int32_t n_engram,
    const int32_t* mtp_targets, int32_t n_mtp) {
    std::vector<LayerRole> roles(static_cast<size_t>(std::max(0, n_layers)));
    if (n_layers <= 0) return roles;

    for (int32_t l = 0; l < n_layers; ++l) {
        LayerRole r;
        r.layer_id = l;
        r.has_engram = contains(engram_layers, n_engram, l);
        r.is_kv_source = contains(kv_source_layers, n_kv_src, l);
        r.is_index_source = contains(index_source_layers, n_idx_src, l);
        r.is_candidate_source = (l == candidate_source_layer);
        // 官方：uses_candidates = 0 <= candidate_source_layer < layer_id
        r.uses_candidates = (candidate_source_layer >= 0) &&
                            (candidate_source_layer < l);
        r.is_mtp_target = contains(mtp_targets, n_mtp, l);
        // compress_ratios 有 n_ratios 项；MTP 层的 ratio 在末尾
        r.compress_ratio = (l < n_ratios) ? compress_ratios[l] : 0;
        roles[static_cast<size_t>(l)] = r;
    }
    return roles;
}

void make_identity_pre_mix(float* pre_mix, int32_t hc_mult) {
    if (!pre_mix || hc_mult <= 0) return;
    // 官方 make_identity_pre_mix：pre_mix[:, :, 0] = 1.0，其余 0
    // 注意是 one-hot，不是平均。注释里 "initial one-hot mix" 说得很清楚。
    for (int32_t j = 0; j < hc_mult; ++j) {
        pre_mix[j] = (j == 0) ? 1.0f : 0.0f;
    }
}

}  // namespace dsv41
