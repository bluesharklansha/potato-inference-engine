// ============================================================================
// gsq_rco.hpp —— GSQ-RCO 适配支持
//
// GSQ-RCO 是什么（实测确认）：
//   ISTA DASLab 的**非均匀混合精度** GGUF 量化，不是新张量类型。
//   同一个张量名在不同层用不同量化类型，例如：
//     ffn_gate_exps.weight  48 层用了 IQ1_M / IQ2_S / IQ2_XXS 三种
//     attn_gate.weight      36 层用了 IQ3_S / IQ4_XS / Q6_K
//
// 本文件提供三件事：
//
//   1. 逐张量类型识别（其实 GgufLoader 已经做到了——它按张量存 type_id，
//      从不在层级别假设统一类型。所以「逐张量读类型」这条天然满足）
//
//   2. 补齐缺失的解码器调度（IQ3_S / IQ2_S / IQ4_XS / IQ1_M）
//
//   3. 类型 42 = **GGML_TYPE_Q2_0**（已实现）
//
//      最初以为这是未知格式：块长实测 256 权重 / 72 字节，
//      而已知 ggml 类型里没有 72 字节的（最接近 IQ1_S 50、IQ2_XXS 66）。
//
//      实际在 ggml 源码里查到了定义（third_party/llama.cpp/ggml/）：
//          ggml.h:        GGML_TYPE_Q2_0 = 42
//          ggml-common.h: #define QK2_0 64
//                         struct { ggml_half d; uint8_t qs[QK2_0/4]; }  // 18 B
//          ggml-quants.c: y[j] = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d
//
//      **块大小是 64 而不是 256**，所以 256 个元素 = 4 个块 = 72 字节。
//      18/64 = 0.28125 B/elem，与实测的 0.28125 完全一致；
//      838,860,800 元素 × 18/64 = 235,929,600 字节，与实测占位一字不差。
//
//      2-bit 索引映射到 {-1, 0, +1, +2}，解码已在 dequant.cpp 实现，
//      test_q2_0.cpp 19 项验证通过。
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_loader.hpp"

namespace dsv41 {

/// GSQ-RCO 文件里用到、但本项目尚未实现解码器的 ggml 类型
enum class GsqMissingType : int32_t {
    None = -1,
    IQ3_S = 21,     // 块尺寸已知（256/110），缺解码器
    IQ2_S = 22,     // 块尺寸已知（256/82），缺解码器
    IQ4_XS = 23,    // 块尺寸已知（256/136），缺解码器
    IQ1_M = 29,     // 块尺寸已知（256/56 实测），缺解码器
    Type42 = 42,    // Q2_0（块 64/18，已实现）
};

/// 一个 GSQ-RCO 文件的兼容性报告
struct GsqReport {
    bool is_gsq_rco = false;
    std::string model_name;      // general.name
    std::string quantized_by;    // general.quantized_by

    /// 各类型出现次数
    std::vector<std::pair<int32_t, int64_t>> type_counts;

    /// 能解码的类型字节数
    int64_t bytes_decodable = 0;
    /// 缺解码器的类型字节数
    int64_t bytes_missing = 0;

    /// 缺失类型的明细：类型名 -> 张量名列表（最多保留 8 个样本）
    std::vector<std::pair<std::string, std::vector<std::string>>> missing;

    /// 是否含类型 42（硬阻塞）
    bool has_type42 = false;
    int64_t type42_tensors = 0;
    int64_t type42_bytes = 0;

    [[nodiscard]] bool fully_supported() const noexcept {
        return !has_type42 && missing.empty();
    }
    [[nodiscard]] bool usable() const noexcept {
        // 有缺失也能用，只是那些张量读不了
        return bytes_decodable > 0;
    }
};

/// 分析一个已打开的 GGUF 是否 GSQ-RCO、以及能否完整解码。
GsqReport analyze_gsq(const GgufLoader& loader);

/// 人类可读的报告
std::string describe_gsq(const GsqReport& r);

/// 判断某类型本项目能否解码
bool gsq_type_decodable(int32_t type_id);

}  // namespace dsv41
