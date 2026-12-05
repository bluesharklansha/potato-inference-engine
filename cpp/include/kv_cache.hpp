// ============================================================================
// kv_cache.hpp —— 注意力的 KV 缓存
//
// 两类缓存，对齐官方 model.py：
//
//   1. 滑窗缓存（每层都有）
//      形状 [window_size, head_dim] = [128, 512]
//      **环形缓冲**：位置 p 写入槽 p % window_size
//      与序列长度无关，固定 128*512*4 = 256 KB / 层
//      40 层合计 10.5 MB
//
//   2. 压缩缓存（仅 kv_source_layers: 2/8/14/20）
//      形状 [max_seq_len / ratio, head_dim]
//      每 ratio 个 token 池化成 1 个 latent
//      ratio=2 时 1M 上下文需要 524288 * 512 * 4 = 1074 MB
//      只有 4 层需要，且其中层 20 是 ratio=1
//
// 量化：
//   用户要求 K/V 可独立设精度，且支持按位置分段。
//   tier_model.hpp 的 HybridKvPolicy 定义了「上下文位置比例 -> (k_bits, v_bits)」。
//   本实现提供 fp32 / int8 / int4 三档，行内按 32 元素分块量化。
//
// ★ 与模型卡的差异
//   模型卡称全局 KV 890 B/token（FP4 E2M1 + E4M3 scale/16通道）。
//   我们用的是 fp32/int8/int4 通用量化，**达不到 890 B/token**。
//   以 ratio=2 的 4 层、1M 上下文、int8 计：
//     524288 * 512 * (1 + 2/32) 字节 ≈ 290 MB，仍远大于官方。
//   这是已知差距，不影响正确性，只影响最大可用上下文。
// ============================================================================
#pragma once

#include <cstdint>
#include <vector>

#include "tier_model.hpp"

namespace dsv41 {

/// KV 精度档
enum class KvDtype : uint8_t {
    F32 = 0,   // 4 字节/元素
    I8 = 1,    // 1 字节/元素 + 每 32 个 2 字节 scale
    I4 = 2,    // 0.5 字节/元素 + 每 32 个 2 字节 scale
    E4M3 = 3,  // 1 byte/elem, no scale, matches official fp8 KV
};

/// 每个元素实际占用的字节（含 scale 摊薄）
double kv_bytes_per_elem(KvDtype t);

/// KV 量化块大小
constexpr int32_t kKvBlock = 32;

/// 一层的 KV 缓存
class LayerKvCache {
public:
    /// 初始化。
    ///
    /// window_size: 滑窗大小（128）
    /// head_dim:    每头维度（512）
    /// compress_ratio: 0 表示不压缩（纯滑窗层）
    /// max_positions:  压缩缓存的最大 latent 数（= max_seq_len / ratio）
    /// dtype:       初始精度
    bool init(int32_t window_size, int32_t head_dim, int32_t compress_ratio,
              int64_t max_positions, KvDtype dtype, std::string* error = nullptr);

    [[nodiscard]] bool ready() const noexcept { return window_size_ > 0; }

    // ---- 滑窗 ----

    /// 写入一个 KV 向量（长度 head_dim）到环形缓冲的槽 pos % window_size。
    ///
    /// kv 是已归一化、已 RoPE、已量化的 fp32 值，本函数按当前 dtype 存。
    bool write_window(int64_t pos, const float* kv);

    /// 读第 slot 个环形槽（slot 在 [0, window_size)）。
    ///
    /// out 长度 head_dim。
    bool read_window(int32_t slot, float* out) const;

    // ---- 诊断：整条滑窗的字节快照 ----
    //
    // 只有 DSV41_AB_ATTN 的对拍需要它：批量路径会一次写入 n 个位置，
    // 而逐 token 的参考实现必须在「写之前」的缓存上重算一遍。
    // 存的是编码后的原始字节（I8 时 128 x 544 = 68 KB），不做任何解释。
    [[nodiscard]] int64_t window_bytes() const noexcept {
        return static_cast<int64_t>(window_.size());
    }
    bool save_window(std::vector<uint8_t>* dst) const;
    bool restore_window(const std::vector<uint8_t>& src);

    // ---- 压缩 ----

    /// 写入第 group 个压缩 latent（长度 head_dim）。
    bool write_compress(int64_t group, const float* latent);

    /// 读第 group 个压缩 latent
    bool read_compress(int64_t group, float* out) const;

    /// 转发用的写入入口（见 .cpp 里 write_compress 的说明）。
    bool const_cast_write_compress(int64_t group, const float* latent) const;

    /// 让本层的压缩缓存指向另一层（跨层共享）。
    ///
    /// 与官方 source_layer_of 的静态映射对应：
    ///   所有非 kv_source 的 ratio>0 层 -> 指向 layer 20 的缓存
    ///
    /// 注意：必须在 init() 之后、forward 之前调用。
    /// 源层必须比本层先初始化，且生命周期覆盖本层。
    void share_compress_from(const LayerKvCache* src) noexcept {
        compress_src_ = (src != nullptr && src != this) ? src : nullptr;
    }

    /// 本层是否共享了别的层的压缩缓存
    [[nodiscard]] bool compress_is_shared() const noexcept {
        return compress_src_ != nullptr;
    }

    [[nodiscard]] int32_t compress_ratio() const noexcept { return compress_ratio_; }
    [[nodiscard]] int64_t max_positions() const noexcept { return max_positions_; }

    /// 已写入的压缩 latent 数
    [[nodiscard]] int64_t filled_positions() const noexcept { return filled_; }

    /// 切换精度。已有数据会被重算（有损）。
    bool set_dtype(KvDtype t);

    [[nodiscard]] KvDtype dtype() const noexcept { return dtype_; }

    /// 释放显存/内存
    void clear();

    /// 占用字节
    [[nodiscard]] int64_t bytes() const;

    /// 描述
    [[nodiscard]] std::string describe() const;

private:
    /// 把 n 个 fp32 按 dtype 编码到 dst，返回写入的字节数
    static int64_t encode(const float* src, int32_t n, KvDtype dt, uint8_t* dst);
    /// 从 src 解码 n 个到 dst
    static bool decode(const uint8_t* src, int32_t n, KvDtype dt, float* dst);
    /// 单个向量（head_dim 个）的存储字节数
    [[nodiscard]] int64_t vec_bytes(KvDtype dt) const;

    int32_t window_size_ = 0;
    int32_t head_dim_ = 0;
    int32_t compress_ratio_ = 0;
    int64_t max_positions_ = 0;
    int64_t filled_ = 0;
    KvDtype dtype_ = KvDtype::F32;

    /// 压缩 KV 的来源层（跨层共享）。
    ///
    /// 官方所有 ratio>0 的层都读 shared_attn.compress_kv，
    /// 但只有 kv_source 层（本模型是 2/8/14/20）真正写入。
    ///
    /// 我们的实现是每层独立缓存，所以非 source 层必须显式指向
    /// source 层的缓存，否则会读到自己那张全零的表。
    ///
    /// nullptr 表示用本层自己的（source 层）。
    const LayerKvCache* compress_src_ = nullptr;

    // 滑窗：window_size 个槽，每槽 vec_bytes(dtype)
    std::vector<uint8_t> window_;
    // 压缩：max_positions 个 latent
    std::vector<uint8_t> compress_;
};

}  // namespace dsv41
