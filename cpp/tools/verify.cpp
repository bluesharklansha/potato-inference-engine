// ============================================================================
// 验证程序：在不加载任何权重的情况下，检查放置与预取逻辑。
//
// 这不是 CUDA 后端，是纯 CPU 的账目核对工具。编译命令见 cpp/README.md。
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "expert_layout.hpp"
#include "placement.hpp"
#include "spec_prefetch.hpp"
#include "tier_model.hpp"

using namespace dsv41;

namespace {

struct Args {
    const QuantFormat* fmt = &kUDIQ1S;
    double ram_gib = 40.0;
    double optane_gib = 0.0;
    double ssd_gib = 0.0;
    double gpu0_gbps = 2.0;   // 实测 Gen1 x8
    double gpu1_gbps = 2.0;
    double numa_gbps = 17.0;  // 每节点 DRAM 带宽（双路合计 34）
    // CPU 侧缓存。默认值取开发机：双路 E5-2696v3，
    // L3 45 MB/路，L2 256 KB x18 核，L1 32 KB x18 x2。
    double l3_mb_per_node = 45.0;
    double l2_mb_per_node = 4.5;
    double l1_mb_per_node = 1.15;
    bool priority = true;
    bool verbose = false;
};

void usage() {
    std::printf(
        "用法: dsv41_verify [选项]\n"
        "  --quant <name>    量化格式: UD-IQ1_S|UD-IQ1_M|UD-Q2_K_XL|Q2_K|FP4-native\n"
        "  --ram <GiB>       L2 可用内存 (默认 40)\n"
        "  --optane <GiB>    L3 傲腾容量 (默认 0)\n"
        "  --ssd <GiB>       L4 SSD 缓存容量 (默认 0)\n"
        "  --link <a,b>      GPU0,GPU1 链路 GB/s (默认 2,2)\n"
        "  --numa-bw <GB/s>  NUMA 通路带宽 (默认 34)\n"
        "  --uniform         用均分策略\n"
        "  -v                打印明细\n");
}

const QuantFormat* pick_format(const std::string& n) {
    if (n == "UD-IQ1_S") return &kUDIQ1S;
    if (n == "UD-IQ1_M") return &kUDIQ1M;
    if (n == "UD-IQ3_XXS") return &kUDIQ3XXS;
    if (n == "UD-Q2_K_XL") return &kUDQ2KXL;
    if (n == "Q2_K") return &kQ2K;
    if (n == "FP4-native") return &kFP4Native;
    if (n == "Bonsai-PTQ1_0") return &kBonsaiPTQ10;
    if (n == "Bonsai-PQ2_0") return &kBonsaiPQ20;
    return nullptr;
}

StorageConfig build(const Args& a) {
    StorageConfig s;

    // ---- L1：四个整体 ----
    // GPU0 / GPU1：显存
    HotUnit g0;
    g0.id = 0;
    g0.media = MediaKind::Vram;
    g0.capacity_bytes = 8 * kGiB;
    g0.bandwidth_bytes_per_sec = static_cast<int64_t>(a.gpu0_gbps * kGiB);
    g0.numa_node = 0;

    HotUnit g1;
    g1.id = 1;
    g1.media = MediaKind::Vram;
    g1.capacity_bytes = 8 * kGiB;
    g1.bandwidth_bytes_per_sec = static_cast<int64_t>(a.gpu1_gbps * kGiB);
    g1.numa_node = 1;

    // NUMA0 / NUMA1：CPU 侧通路。
    // 容量按「该节点可用内存」计——专家得有地方放。
    // 但价值（effective_score）取决于 L3 能钉住多少热专家，见 HotUnit 注释。
    const int64_t per_numa_ram = static_cast<int64_t>(a.ram_gib * kGiB) / 2;
    HotUnit n0;
    n0.id = 2;
    n0.media = MediaKind::Dimm;
    n0.capacity_bytes = per_numa_ram;
    n0.bandwidth_bytes_per_sec = static_cast<int64_t>(a.numa_gbps * kGiB);
    n0.numa_node = 0;
    n0.l3_cache_bytes = static_cast<int64_t>(a.l3_mb_per_node * 1024 * 1024);
    n0.l2_cache_bytes = static_cast<int64_t>(a.l2_mb_per_node * 1024 * 1024);
    n0.l1_cache_bytes = static_cast<int64_t>(a.l1_mb_per_node * 1024 * 1024);

    HotUnit n1 = n0;
    n1.id = 3;
    n1.numa_node = 1;

    s.units = {g0, g1, n0, n1};

    s.split_policy = a.priority ? SplitPolicy::Priority : SplitPolicy::Uniform;
    s.vram_weight_fraction = 0.92;
    s.ram_budget_bytes = static_cast<int64_t>(a.ram_gib * kGiB);
    s.numa_nodes = 2;
    s.pin_expert_to_numa = true;

    if (a.optane_gib > 0) {
        s.optane.tier = Tier::L3_Optane;
        s.optane.media = MediaKind::Optane;
        s.optane.path = "/mnt/optane";
        s.optane.capacity_bytes = static_cast<int64_t>(a.optane_gib * kGiB);
    }
    if (a.ssd_gib > 0) {
        s.ssd_cache.tier = Tier::L4_SsdCache;
        s.ssd_cache.media = MediaKind::Nvme;
        s.ssd_cache.path = "/mnt/nvme";
        s.ssd_cache.capacity_bytes = static_cast<int64_t>(a.ssd_gib * kGiB);
    }

    auto presets = builtin_kv_presets();
    for (auto& p : presets) {
        if (p.name == "sliding") { s.kv_policy = p; break; }
    }
    return s;
}

/// 预取命中率的上界估计。
///
/// 这里不做真实路由模拟——那需要真实模型的 router 权重。
/// 给出的是"若上一 token 的专家集合能预测下一 token 的 6 个专家中的 k 个"
/// 这一假设下的收益区间，用来判断预取值不值得做。
void report_prefetch(const Args& a, const StorageConfig& s) {
    (void)s;  // 当前只用到 a；保留参数以便后续按实际 unit 分布细化
    const int64_t eb = a.fmt->expert_bytes(kCfg);
    TransitionTable hist;

    // 构造一个"专家按 token 类型聚簇"的合成转移表：
    // 每个专家以自身为中心，向同簇邻近专家的转移概率高。
    // 这是用户假设（专家按 token 类型划分）的最简形式。
    constexpr int32_t kCluster = 8;
    for (int32_t layer = 0; layer < 1; ++layer) {
        for (int32_t p = 0; p < 384; ++p) {
            for (int32_t d = 0; d < kCluster; ++d) {
                int32_t n = (p + d) % 384;
                const int32_t reps = (d == 0 ? 6 : 2);
                for (int r = 0; r < reps; ++r) {
                    hist.observe(layer, &p, 1, &n, 1);
                }
            }
        }
    }

    SpeculativePrefetcher pf;
    const int64_t bw = static_cast<int64_t>(a.gpu0_gbps * kGiB);
    // 假设一个解码步约 50 ms（20 tok/s 量级），预取窗口取该步内 GPU 忙碌的时长
    constexpr double kStepSeconds = 0.05;

    auto cands = pf.plan(hist, 0, {0, 1, 2, 3, 4, 5}, eb, bw, kStepSeconds);

    std::printf("\n[投机预取] 单层候选（假设专家按 token 类型聚簇，簇宽 %d）\n",
                kCluster);
    std::printf("  链路 %.1f GB/s，窗口 %.0f ms，预算比例 %.0f%%\n",
                a.gpu0_gbps, kStepSeconds * 1000.0, 60.0);
    std::printf("  生成候选 %zu 个，共 %.2f MB\n",
                cands.size(),
                static_cast<double>(cands.size()) * static_cast<double>(eb) / 1e6);
    int64_t bytes = 0;
    for (size_t i = 0; i < cands.size() && i < 8; ++i) {
        std::printf("    E%-3d conf=%.3f\n", cands[i].expert,
                    static_cast<double>(cands[i].confidence));
        bytes += cands[i].bytes;
    }
    if (cands.size() > 8) std::printf("    ...\n");

    // 理论收益：被命中的预取省下一整次链路搬运
    const double need = static_cast<double>(kCfg.per_token_stream_bytes(
                            a.fmt->bits_per_weight));
    const double saved = static_cast<double>(bytes);
    std::printf("  若全部命中：本步省下 %.2f MB 链路流量（占每 token %.1f%%）\n",
                saved / 1e6, need > 0 ? saved / need * 100.0 : 0.0);

    // 上面这个百分比是**上界**，不是预期值。必须说清楚：
    // 它假设上一 token 的每个专家都能准确预测下一 token 的对应专家，
    // 且全部命中、零竞争。真实命中率取决于实际路由日志，
    // 而合成转移表无法代表真实分布。
    std::printf("  注意：这是上界。合成簇表假设了理想的类型局部性，\n"
                "        真实命中率需用实跑的路由日志校准。\n");

    // 更诚实的指标：链路利用率。预取吃掉的份额直接反映它对必需搬运的挤压。
    const double step_capacity =
        a.gpu0_gbps * 1e9 * kStepSeconds;  // 该步链路总字节容量
    if (step_capacity > 0) {
        std::printf("  本步链路上限 %.2f MB，预取占用 %.1f%%（预算上限 60%%）\n",
                    step_capacity / 1e6, saved / step_capacity * 100.0);
    }
    std::printf("  参照：每 token 必需 %.2f MB；链路 %.1f GiB/s 在 %.0f ms 内"
                "可搬 %.1f MB\n", need / 1e6, a.gpu0_gbps,
                kStepSeconds * 1000.0, step_capacity / 1e6);
    if (a.verbose) {
        std::printf("  调试: need=%.2f MB saved=%.2f MB\n",
                    need / 1e6, saved / 1e6);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "缺少参数值: %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--quant") {
            const char* v = next("--quant");
            const QuantFormat* f = pick_format(v);
            if (!f) { std::fprintf(stderr, "未知量化: %s\n", v); return 2; }
            a.fmt = f;
        } else if (k == "--ram") {
            a.ram_gib = std::atof(next("--ram"));
        } else if (k == "--optane") {
            a.optane_gib = std::atof(next("--optane"));
        } else if (k == "--ssd") {
            a.ssd_gib = std::atof(next("--ssd"));
        } else if (k == "--link") {
            // 用 strtod 而非 sscanf：sscanf 在 MSVC 上触发 C4996 弃用警告，
            // 且 strtod 能给出精确的解析进度。
            const char* v = next("--link");
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            double y = 0.0;
            bool ok = (end != v);
            if (ok && *end == ',') {
                const char* p2 = end + 1;
                y = std::strtod(p2, &end);
                ok = (end != p2) && (*end == '\0');
            } else {
                ok = false;
            }
            if (!ok) {
                std::fprintf(stderr, "--link 需形如 8,2\n");
                return 2;
            }
            a.gpu0_gbps = x;
            a.gpu1_gbps = y;
        } else if (k == "--numa-bw") {
            a.numa_gbps = std::atof(next("--numa-bw"));
        } else if (k == "--l3-mb") {
            a.l3_mb_per_node = std::atof(next("--l3-mb"));
        } else if (k == "--l2-mb") {
            a.l2_mb_per_node = std::atof(next("--l2-mb"));
        } else if (k == "--uniform") {
            a.priority = false;
        } else if (k == "-v") {
            a.verbose = true;
        } else if (k == "-h" || k == "--help") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "未知参数: %s\n", k.c_str());
            usage();
            return 2;
        }
    }

    std::printf("==============================================================\n");
    std::printf(" DeepSeek-V4.1-Flash-1017  可行性验证  %.48s\n",
                std::string(kModelId).c_str());
    std::printf("==============================================================\n");

    std::printf("\n[模型]\n");
    std::printf("  层数 %d   路由专家 %d/层   槽位总计 %lld\n",
                kCfg.num_hidden_layers, kCfg.n_routed_experts,
                static_cast<long long>(kCfg.total_expert_slots()));
    std::printf("  每 token 激活 %d 路由 + %d 共享 = %d 个\n",
                kCfg.num_experts_per_tok, kCfg.n_shared_experts,
                kCfg.active_experts_per_token());
    std::printf("  激活比 %.2f%%\n", kCfg.activation_ratio() * 100.0);
    std::printf("  量化 %s  %.2f bpw\n", std::string(a.fmt->name).c_str(),
                a.fmt->bits_per_weight);
    // 用真实布局而非名义 bpw 推算尺寸。
    // 对 UD 变长格式，名义 bpw 会低估方差：IQ3_XXS 的 down 是 MXFP4(4.25bpw)、
    // gate/up 是 IQ2_XS|IQ2_XXS(2.31|2.06bpw)，逐层不同。
    auto layout = make_layout(kCfg, *a.fmt);
    const bool uni = layout->is_uniform();

    std::printf("  布局 %s\n", layout->describe().c_str());

    // 每 token 的专家字节：取该 token 可能命中的层实际尺寸
    auto per_token_bytes = [&]() -> int64_t {
        if (uni) {
            return layout->uniform_bytes() * kCfg.active_experts_per_token();
        }
        // 变长：按层平均
        int64_t sum = 0;
        int32_t n_with = 0;
        for (int32_t l = 0; l < kCfg.num_hidden_layers; ++l) {
            const int64_t b = layout->bytes_of(l, 0);
            if (b > 0) { sum += b; ++n_with; }
        }
        if (!n_with) return 0;
        const int64_t avg = sum / n_with;
        return avg * kCfg.active_experts_per_token();
    }();
    const int64_t per_expert_repr =
        uni ? layout->uniform_bytes() : layout->bytes_of(0, 0);

    std::printf("  单专家 %.2f MB   每 token 上限 %.2f MB\n",
                static_cast<double>(per_expert_repr) / 1e6,
                static_cast<double>(per_token_bytes) / 1e6);

    StorageConfig s = build(a);

    std::printf("\n[L1 四个整体]\n");
    constexpr double kGiBd = 1024.0 * 1024.0 * 1024.0;
    const int64_t eb0 = per_expert_repr;
    const int64_t slots0 = kCfg.total_expert_slots();
    for (const auto& u : s.units) {
        std::printf("  unit%d  %-4s  容量 %6.2f GiB  带宽 %5.2f GiB/s  NUMA%d",
                    u.id,
                    u.is_gpu() ? "显存" : "CPU",
                    static_cast<double>(u.capacity_bytes) / kGiBd,
                    static_cast<double>(u.bandwidth_bytes_per_sec) / kGiBd,
                    u.numa_node);
        if (!u.is_gpu()) {
            const int64_t cs = u.cache_resident_slots(eb0);
            std::printf("  L3 %.0f MiB 可钉 %lld 槽(%.2f%%)",
                        static_cast<double>(u.l3_cache_bytes) / (1024.0 * 1024.0),
                        static_cast<long long>(cs),
                        slots0 ? 100.0 * static_cast<double>(cs) /
                                 static_cast<double>(slots0) : 0.0);
        }
        std::printf("\n");
    }
    std::printf("  注：CPU 单元的容量按内存计，但价值取决于 L3 能钉住多少热专家。\n"
                "     窄带共享内存（DDR3/DDR4）跑专家流式会被延迟拖垮，\n"
                "     大三缓平台（Xeon Max / 3D V-Cache）才是 CPU 真正能帮扶的场景。\n");

    PlacementPlan plan = plan_placement(kCfg, s, *a.fmt);
    std::printf("\n[放置] %s 策略\n",
                a.priority ? "优先级" : "均分");
    std::printf("%s", plan.summary().c_str());

    // L2 可能为 0：当 L1 的 CPU 单元已经吃掉全部 ram_budget 时，
    // 物理上不存在「额外的内存层」。这不是 bug，是配置语义决定的结果。
    {
        int64_t numa_used = 0;
        for (size_t i = 0; i < s.units.size(); ++i) {
            if (!s.units[i].is_gpu()) numa_used += plan.per_unit_bytes[i];
        }
        if (plan.bytes_in_tier[2] == 0 && numa_used > 0) {
            std::printf(
                "  注：L2 为 0 —— L1 的 CPU 单元已占用 %.2f GiB，"
                "等于 ram_budget，\n"
                "      物理上不存在额外的内存层。要保留 L2，"
                "可把 --ram 调大或缩小单元容量。\n",
                static_cast<double>(numa_used) / kGiBd);
        }
    }

    auto problems = s.validate();
    std::printf("\n[校验]\n");
    if (problems.empty()) {
        std::printf("  配置自洽\n");
    } else {
        for (const auto& p : problems) std::printf("  ! %s\n", p.c_str());
    }

    report_prefetch(a, s);

    std::printf("\n[KV 预设]\n");
    for (const auto& p : builtin_kv_presets()) {
        std::printf("  %-12s", p.name.c_str());
        for (const auto& seg : p.segments)
            std::printf(" <=%.0f%%:%db/%db", seg.upper_ratio * 100.0,
                        seg.k_bits, seg.v_bits);
        std::printf("\n");
    }

    return 0;
}
