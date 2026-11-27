// ============================================================================
// expert_slice.cpp
// ============================================================================
#include "expert_slice.hpp"

#include <sstream>

namespace dsv41 {

namespace {

int64_t prod(const std::vector<int64_t>& v, size_t from, size_t to) {
    int64_t n = 1;
    for (size_t i = from; i < to && i < v.size(); ++i) n *= v[i];
    return n;
}

}  // namespace

int64_t expert_offset_in_tensor(const TensorRef& t, int32_t expert) {
    // 必须是 3 维，最后一维是专家数
    if (t.shape.size() != 3) return -1;
    if (expert < 0 || expert >= t.shape[2]) return -1;

    int64_t block_elems = 0, block_bytes = 0;
    if (!ggml_block_info(t.type, &block_elems, &block_bytes)) return -1;

    // 每个专家的元素数 = d0 * d1
    const int64_t per_expert_elems = prod(t.shape, 0, 2);
    if (per_expert_elems % block_elems != 0) return -1;

    const int64_t per_expert_bytes =
        (per_expert_elems / block_elems) * block_bytes;

    // 专家在张量内连续排列，第 e 个的起点是 e * per_expert_bytes
    return static_cast<int64_t>(expert) * per_expert_bytes;
}

int64_t expert_bytes_in_tensor(const TensorRef& t) {
    if (t.shape.size() != 3) return -1;

    int64_t block_elems = 0, block_bytes = 0;
    if (!ggml_block_info(t.type, &block_elems, &block_bytes)) return -1;

    const int64_t per_expert_elems = prod(t.shape, 0, 2);
    if (per_expert_elems % block_elems != 0) return -1;
    return (per_expert_elems / block_elems) * block_bytes;
}

ExpertSlicer::ExpertSlicer(const GgufLoader& loader) : loader_(&loader) {
    // V4.1 的层数从元数据读，读不到按 40
    int64_t n_layers = loader.meta_int("deepseek41.block_count", 40);
    if (n_layers <= 0 || n_layers > 512) n_layers = 40;

    layers_.resize(static_cast<size_t>(n_layers));
    for (int32_t l = 0; l < n_layers; ++l) {
        LayerTensors& lt = layers_[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lt.gate = loader.find(p + "ffn_gate_exps.weight");
        lt.up   = loader.find(p + "ffn_up_exps.weight");
        lt.down = loader.find(p + "ffn_down_exps.weight");
        if (lt.gate && lt.up && lt.down) ++n_expert_layers_;
    }
}

bool ExpertSlicer::has_layer(int32_t layer) const {
    if (layer < 0 || layer >= static_cast<int32_t>(layers_.size()))
        return false;
    const LayerTensors& lt = layers_[static_cast<size_t>(layer)];
    return lt.gate && lt.up && lt.down;
}

int32_t ExpertSlicer::expert_count(int32_t layer) const {
    if (!has_layer(layer)) return 0;
    const auto& g = *layers_[static_cast<size_t>(layer)].gate;
    return g.shape.size() == 3 ? static_cast<int32_t>(g.shape[2]) : 0;
}

int64_t ExpertSlicer::expert_bytes(int32_t layer) const {
    if (!has_layer(layer)) return 0;
    const auto& lt = layers_[static_cast<size_t>(layer)];
    int64_t s = 0;
    for (const TensorRef* t : {lt.gate, lt.up, lt.down}) {
        const int64_t b = expert_bytes_in_tensor(*t);
        if (b > 0) s += b;
    }
    return s;
}

bool ExpertSlicer::layer_geometry(int32_t layer, int64_t* gate_bytes,
                                  int64_t* up_bytes,
                                  int64_t* down_bytes) const {
    if (!has_layer(layer)) return false;
    const auto& lt = layers_[static_cast<size_t>(layer)];
    if (gate_bytes) *gate_bytes = expert_bytes_in_tensor(*lt.gate);
    if (up_bytes)   *up_bytes = expert_bytes_in_tensor(*lt.up);
    if (down_bytes) *down_bytes = expert_bytes_in_tensor(*lt.down);
    return true;
}

ExpertTensors ExpertSlicer::slice(int32_t layer, int32_t expert) const {
    ExpertTensors out;
    if (!has_layer(layer)) return out;

    const auto& lt = layers_[static_cast<size_t>(layer)];

    auto one = [&](const TensorRef& t) -> ExpertSlice {
        ExpertSlice s;
        const int64_t off = expert_offset_in_tensor(t, expert);
        const int64_t len = expert_bytes_in_tensor(t);
        if (off < 0 || len <= 0) return s;

        const uint8_t* base = loader_->data(t);
        if (!base) return s;

        // 越界保护：切片的终点必须在张量范围内
        if (off + len > t.n_bytes) return s;

        s.ptr = base + off;
        s.bytes = len;
        s.type = t.type;
        if (t.shape.size() == 3) {
            s.rows = t.shape[0];
            s.cols = t.shape[1];
        }
        return s;
    };

    out.gate = one(*lt.gate);
    out.up   = one(*lt.up);
    out.down = one(*lt.down);
    return out;
}

std::string ExpertSlicer::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);
    os << "专家层 " << n_expert_layers_ << " / " << layers_.size() << "\n";
    for (size_t l = 0; l < layers_.size(); ++l) {
        if (!has_layer(static_cast<int32_t>(l))) continue;
        int64_t g = 0, u = 0, d = 0;
        if (!layer_geometry(static_cast<int32_t>(l), &g, &u, &d)) continue;
        const int32_t n = expert_count(static_cast<int32_t>(l));
        os << "  blk." << l << "  " << n << " 专家  "
           << "单专家 " << static_cast<double>(g + u + d) / 1e6 << " MB"
           << "  (gate " << static_cast<double>(g) / 1e6
           << " + up " << static_cast<double>(u) / 1e6
           << " + down " << static_cast<double>(d) / 1e6 << ")\n";
        if (l >= 3) { os << "  ...（其余层同理）\n"; break; }
    }
    return os.str();
}

}  // namespace dsv41
