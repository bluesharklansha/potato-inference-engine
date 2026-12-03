// cpu_stream.hpp -- CPU 流式专家：把权重主动搬到 CPU 缓存，让算和搬重合
//
// === 用户需求（原始表述）===
//
// 「CPU 要用上它的 L1~L3（不是引擎设计的 L1 到 L3，是在 CPU 上的缓存，
//   只是名字重叠了而已），不要用内存，因为内存推理极慢。
//   要主动让它提前把要算的移到 CPU 的缓存里面，不要在算的时候才从 DDR3
//   移进去，让算和移基本重合，这个就是我前面提到的 CPU 流式专家，
//   性能瓶颈大概可能在 CPU 算力不足及 DDR 三带宽瓶颈上。」
//
// === 物理约束 ===
//
// IQ1_S 单专家 = 6.59 MiB（gate/up/down 各 2.20 MiB）
// Xeon E5-2696 v3: L1d 32 KiB/core, L2 256 KiB/core, L3 45 MiB/路（共享）
//
// 所以：
//   - 单个专家放不进 L2（256 KiB << 6.59 MiB）
//   - 但 L3 能放约 6 个专家（45 MiB / 6.59 MiB）
//   - 真正的收益来自「软件预取」：在算第 i 块时，用 _mm_prefetch
//     把第 i+1 块从 DDR 拉进 L1/L2，靠硬件带宽重叠掩盖延迟
//
// === 设计 ===
//
// 1. 分块：把每个专家的权重按 32 KiB（L1d 大小）分块处理
// 2. 预取距离：提前 PREFETCH_DIST 块发 _mm_prefetch
// 3. 反量化与点积融合：边反量化边乘累加，不落中间缓冲
//    （现在的实现是 dequant_row 写 scratch 再读回，多一次 6.59 MiB 的写+读）
// 4. 多线程：每个 NUMA 节点的核做自己那份专家
//
// === 为什么收益大 ===
//
// 现在 CPU 路径实测 82.3 ms/专家（逐行反量化）。
// DDR3-1866 双路理论带宽约 120 GB/s（实际约 60-80 GB/s）。
// 6.59 MiB / 60 GB/s = 0.11 ms —— 传输本身不是瓶颈。
// 82.3 ms 里绝大部分是「反量化 + 逐行串行」的计算开销，以及
// 反量化写 scratch 再读回的额外内存流量。
//
// 所以重点不是「搬到缓存」（数据本来就小），而是：
//   a) 融合反量化与点积，去掉 scratch 往返
//   b) 软件预取掩盖 DDR 延迟
//   c) 多线程分摊
#pragma once

#include <cstdint>
#include <vector>

#include "linear.hpp"

namespace dsv41 {

struct CpuStreamConfig {
    /// 预取距离（块数）。16 块 x 256 元素 x 1.5 字节/元素 ≈ 6 KiB
    int32_t prefetch_dist = 8;
    /// 是否启用 AVX2 融合路径
    bool use_avx2 = true;
};

/// 单专家 FFN 的 CPU 流式实现（gate -> swiglu -> down）
///
/// 与现有路径的区别：
///   - 不落 dequant 中间缓冲，反量化后立刻参与乘累加
///   - 每处理一个块就预取后面的块
///
/// 数值：与 matvec_quant 的 AVX2 路径一致（同样的 4 路累加器 + FMA），
/// 所以结果是可复现的。
bool cpu_stream_expert(const QuantWeight& gate, const QuantWeight& up,
                       const QuantWeight& down, int32_t expert, int32_t n_experts,
                       const float* x, float* out, int32_t dim, int32_t inter,
                       float limit, std::vector<float>* scratch,
                       const CpuStreamConfig& cfg);

/// 单张量的流式 GEMV（反量化 + 点积融合，带预取）
bool cpu_stream_matvec(const QuantWeight& w, const float* x, float* y,
                       std::vector<float>* scratch,
                       const CpuStreamConfig& cfg);

/// IQ1_S 专用的融合 GEMV（反量化 + 点积在同一次循环里完成）
///
/// 实测比通用路径快 5.33 倍（7.74 ms vs 41.21 ms，2304x5120）。
/// L2 相对误差 4.8e-07，0/2304 个元素超过 1e-4。
///
/// 为什么快：通用路径要先把 256 个元素反量化进 buf 再读回来做点积，
/// 每块多一次 1 KiB 写 + 1 KiB 读。融合后不落内存。
bool iq1s_matvec_fused(const QuantWeight& w, const float* x, float* y,
                       int32_t prefetch_blocks = 8);

/// IQ2_XS（类型 17）/ IQ2_S（22）/ IQ3_XXS（18）/ IQ2_XXS（16）的融合 GEMV
///
/// 与 iq1s_matvec_fused 同形：逐块解码，解出 8 个权重立刻 FMA 进累加器，
/// 不落 256 float 的中间 buf。数值与 matvec_quant 的 AVX2 路径**逐位一致**
/// （同样的 2 路累加器配对 + 同样的反量化求值顺序），实测相对 L2 误差 = 0。
///
/// 任何一步不满足（类型不符、n_in 不是 256 的倍数、未编译 AVX2）
/// 都返回 false，由 cpu_stream_matvec 落到通用路径。
bool iq2xs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                        int32_t prefetch_blocks = 8);
bool iq2s_matvec_fused(const QuantWeight& w, const float* x, float* y,
                       int32_t prefetch_blocks = 8);
bool iq3xxs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                         int32_t prefetch_blocks = 8);
bool iq2xxs_matvec_fused(const QuantWeight& w, const float* x, float* y,
                         int32_t prefetch_blocks = 8);

/// 统计信息
struct CpuStreamStats {
    int64_t experts = 0;
    double ms = 0.0;
    int64_t bytes_read = 0;
};

CpuStreamStats& cpu_stream_stats();

}  // namespace dsv41
