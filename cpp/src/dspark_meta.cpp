// ============================================================================
//
//
// ============================================================================
#include "dspark_meta.hpp"

#include <cstdio>
#include <cstring>
#include <string>

#include "safetensors.hpp"

namespace dsv41 {

struct DsparkWeights::Impl {
    std::vector<std::unique_ptr<SafetensorsFile>> files;

    const StTensor* find(const std::string& name) const {
        for (const auto& f : files) {
            if (const StTensor* t = f->find(name)) return t;
        }
        return nullptr;
    }

    const uint8_t* data_of(const StTensor* t) const {
        if (!t) return nullptr;
        for (const auto& f : files) {
            if (f->find(t->name) == t) return f->data(*t);
        }
        return nullptr;
    }
};

DsparkWeights::~DsparkWeights() { close(); }

bool DsparkWeights::open(const std::vector<std::string>& paths,
                         const DsparkConfig& cfg, std::string* error) {
    close();
    impl_ = new Impl();
    cfg_ = cfg;

    for (const auto& p : paths) {
        auto f = std::make_unique<SafetensorsFile>();
        std::string e;
        if (!f->open(p, &e)) {
            if (error) *error = p + ": " + e;
            close();
            return false;
        }
        impl_->files.push_back(std::move(f));
    }

    int32_t n_seen = 0;
    for (int32_t l = 0; l < 8; ++l) {
        const std::string prefix = "mtp." + std::to_string(l) + ".";
        bool any = false;
        for (const auto& f : impl_->files) {
            for (const auto& t : f->all()) {
                if (t.name.rfind(prefix, 0) == 0) {
                    any = true;
                    break;
                }
            }
            if (any) break;
        }
        if (any) ++n_seen;
        else break;
    }
    if (n_seen == 0) {
        if (error) *error = " mtp.* ";
        close();
        return false;
    }
    cfg_.n_layers = n_seen;

    layers_.clear();
    layers_.resize(static_cast<size_t>(n_seen));

    for (int32_t l = 0; l < n_seen; ++l) {
        const std::string p = "mtp." + std::to_string(l) + ".";
        DsparkLayerRef& r = layers_[static_cast<size_t>(l)];

        auto get = [&](const std::string& suffix) -> const StTensor* {
            return impl_->find(p + suffix);
        };

        r.attn_sink = get("attn.attn_sink");
        r.q_norm = get("attn.q_norm.weight");
        r.kv_norm = get("attn.kv_norm.weight");
        r.wq_a = get("attn.wq_a.weight");
        r.wq_a_scale = get("attn.wq_a.scale");
        r.wq_b = get("attn.wq_b.weight");
        r.wq_b_scale = get("attn.wq_b.scale");
        r.wkv = get("attn.wkv.weight");
        r.wkv_scale = get("attn.wkv.scale");
        r.wo_a = get("attn.wo_a.weight");
        r.wo_a_scale = get("attn.wo_a.scale");
        r.wo_b = get("attn.wo_b.weight");
        r.wo_b_scale = get("attn.wo_b.scale");

        r.attn_norm = get("attn_norm.weight");
        r.ffn_norm = get("ffn_norm.weight");

        r.gate = get("ffn.gate.weight");
        r.gate_bias = get("ffn.gate.bias");
        r.gate_bias_vl = get("ffn.gate.bias_vl");
        r.shared_w1 = get("ffn.shared_experts.w1.weight");
        r.shared_w1_scale = get("ffn.shared_experts.w1.scale");
        r.shared_w2 = get("ffn.shared_experts.w2.weight");
        r.shared_w2_scale = get("ffn.shared_experts.w2.scale");
        r.shared_w3 = get("ffn.shared_experts.w3.weight");
        r.shared_w3_scale = get("ffn.shared_experts.w3.scale");

        r.hc_attn_base = get("hc_attn_base");
        r.hc_attn_fn = get("hc_attn_fn");
        r.hc_attn_scale = get("hc_attn_scale");
        r.hc_ffn_base = get("hc_ffn_base");
        r.hc_ffn_fn = get("hc_ffn_fn");
        r.hc_ffn_scale = get("hc_ffn_scale");

        r.main_proj = get("main_proj.weight");
        r.main_proj_scale = get("main_proj.scale");
        r.main_norm = get("main_norm.weight");

        r.norm = get("norm.weight");
        r.markov_embed = get("markov_head.embed.weight");
        r.markov_head = get("markov_head.head.weight");
        r.confidence_proj = get("confidence_head.proj.weight");

        const int32_t ne = cfg_.n_routed_experts;
        r.experts.resize(static_cast<size_t>(ne));
        for (int32_t e = 0; e < ne; ++e) {
            const std::string ep =
                p + "ffn.experts." + std::to_string(e) + ".";
            DsparkLayerRef::ExpertRef& er = r.experts[static_cast<size_t>(e)];
            er.w1 = impl_->find(ep + "w1.weight");
            er.w1_scale = impl_->find(ep + "w1.scale");
            er.w2 = impl_->find(ep + "w2.weight");
            er.w2_scale = impl_->find(ep + "w2.scale");
            er.w3 = impl_->find(ep + "w3.weight");
            er.w3_scale = impl_->find(ep + "w3.scale");
        }
    }

    ready_ = true;
    return true;
}

void DsparkWeights::close() {
    ready_ = false;
    layers_.clear();
    if (impl_) { delete impl_; impl_ = nullptr; }
}

const uint8_t* DsparkWeights::ptr(const StTensor* t) const {
    if (!impl_ || !t) return nullptr;
    return impl_->data_of(t);
}

std::string DsparkWeights::describe() const {
    if (!ready_) return "DSpark: \n";
    std::string o;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "DSpark: %d , block_size=%d, noise=%d, "
                  "%d (top-%d), markov_rank=%d\n",
                  cfg_.n_layers, cfg_.block_size, cfg_.noise_token_id,
                  cfg_.n_routed_experts, cfg_.n_activated_experts,
                  cfg_.markov_rank);
    o += buf;
    std::snprintf(buf, sizeof(buf), "  target_layers=[");
    o += buf;
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%d", i ? "," : "",
                      cfg_.target_layer_ids[i]);
        o += buf;
    }
    o += "]\n";
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& r = layers_[static_cast<size_t>(l)];
        int32_t n_exp = 0;
        for (const auto& e : r.experts) {
            if (e.w1 && e.w2 && e.w3) ++n_exp;
        }
        std::snprintf(buf, sizeof(buf),
                      "  mtp.%zu: attn=%s moe=%s main_proj=%s markov=%s "
                      "experts=%d/%d\n",
                      l, r.wq_a ? "ok" : "", r.gate ? "ok" : "",
                      r.main_proj ? "ok" : "-", r.markov_head ? "ok" : "-",
                      n_exp, static_cast<int>(r.experts.size()));
        o += buf;
    }
    return o;
}

}  // namespace dsv41
