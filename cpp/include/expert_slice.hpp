// ============================================================================
// expert_slice.hpp —— 从打包张量中切出单个专家
//
// 实测结构（UD-IQ1_S，解析真实 GGUF 得到）：
//
//   blk.N.ffn_gate_exps.weight   (5120, 2304, 384)  IQ1_S   884.74 MB
//   blk.N.ffn_up_exps.weight     (5120, 2304, 384)  IQ1_S   884.74 MB
//   blk.N.ffn_down_exps.weight   (2304, 5120, 384)  IQ1_S   884.74 MB
//
// 最后一维 = 专家数 384。GGML 的行主序是 dims[0] 变化最快，
// 所以第 e 个专家就是张量里连续的一段：
//
//   expert e 的元素区间 = [e * (d0*d1), (e+1) * (d0*d1))
//   字节区间 = 元素区间 / block_elems * block_bytes
//
// 因为 d0*d1 都是块的整数倍（5308416 = 256 * 20736），
// 每个专家的切片天然对齐到块边界，**不需要跨块重组**。
// 这是能按专家流式搬运的前提。
//
// 三值量化（TQ1_0/TQ2_0）留口不做，见 LOADER.md。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

/// 三种专家权重
enum class ExpertPart : uint8_t {
    Gate = 0,
    Up = 1,
    Down = 2,
};

constexpr int32_t kExpertPartCount = 3;

/// 一个专家在某层某部分的连续区间
struct ExpertSlice {
    const uint8_t* ptr = nullptr;   // 已 mmap 的只读指针
    int64_t bytes = 0;
    GgmlType type = GgmlType::IQ1_S;
    // 元素的逻辑形状（去掉专家维）
    int64_t rows = 0;
    int64_t cols = 0;

    [[nodiscard]] bool valid() const noexcept {
        return ptr != nullptr && bytes > 0;
    }
};

/// 专家的三部分切片
struct ExpertTensors {
    ExpertSlice gate;
    ExpertSlice up;
    ExpertSlice down;

    [[nodiscard]] int64_t total_bytes() const noexcept {
        return gate.bytes + up.bytes + down.bytes;
    }
};

/// 从加载器提供专家切片。
///
/// 名字规则来自实测：
///   blk.{L}.ffn_gate_exps.weight
///   blk.{L}.ffn_up_exps.weight
///   blk.{L}.ffn_down_exps.weight
///
/// 若某层没有专家张量（V4.1 的前几层是稠密层），has_layer() 返回 false。
class ExpertSlicer {
public:
    explicit ExpertSlicer(const GgufLoader& loader);

    /// 该层是否有路由专家
    [[nodiscard]] bool has_layer(int32_t layer) const;

    /// 有专家的层数
    [[nodiscard]] int32_t expert_layer_count() const noexcept {
        return n_expert_layers_;
    }

    /// 该层专家数（tensor 最后一维）
    [[nodiscard]] int32_t expert_count(int32_t layer) const;

    /// 取某层某专家的三部分
    [[nodiscard]] ExpertTensors slice(int32_t layer, int32_t expert) const;

    /// 单专家的总字节数（该层）
    [[nodiscard]] int64_t expert_bytes(int32_t layer) const;

    /// 该层单个张量的每专家字节数（gate/up/down 各自不同时返回各自值）
    [[nodiscard]] bool layer_geometry(int32_t layer, int64_t* gate_bytes,
                                      int64_t* up_bytes,
                                      int64_t* down_bytes) const;

    /// 摘要，用于和 Python 侧的实测值对账
    [[nodiscard]] std::string describe() const;

private:
    struct LayerTensors {
        const TensorRef* gate = nullptr;
        const TensorRef* up = nullptr;
        const TensorRef* down = nullptr;
    };

    const GgufLoader* loader_;
    std::vector<LayerTensors> layers_;
    int32_t n_expert_layers_ = 0;
};

/// 计算某专家在某张量内的字节偏移（相对张量起点）。
///
/// shape 必须长度为 3，最后一维是专家数。
/// 返回 -1 表示形状或类型不支持。
int64_t expert_offset_in_tensor(const TensorRef& t, int32_t expert);

/// 计算某专家在某张量内的字节长度。
int64_t expert_bytes_in_tensor(const TensorRef& t);

}  // namespace dsv41
