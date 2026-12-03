// 实测拆解「非专家部分」：逐子步骤
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "block_forward.hpp"
#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

using namespace dsv41;

namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

ModelParams make_params(int32_t vocab) {
    ModelParams p;
    p.vocab_size = vocab;
    p.n_layers = 40;
    p.max_seq_len = 8;
    p.kv_dtype = KvDtype::I8;
    p.block.dim = 5120;
    p.block.attn.n_heads = 64;
    p.block.attn.head_dim = 512;
    p.block.attn.rope_head_dim = 64;
    p.block.attn.q_lora_rank = 1280;
    p.block.attn.o_lora_rank = 1024;
    p.block.attn.o_groups = 8;
    p.block.attn.window_size = 128;
    p.block.ffn.dim = 5120;
    p.block.ffn.inter_dim = 2304;
    p.block.ffn.n_experts = 384;
    p.index_topk = 512;
    // DSV41_NO_ENGRAM=1：禁用 engram（省 103 GiB mmap，用于排查内存压力导致的 GPU 降频）
    if (const char* ne = std::getenv("DSV41_NO_ENGRAM")) {
        if (ne[0] == '1') p.disable_engram = true;
    }

    // DSV41_SPLIT=1：流式专家拆到多卡（每卡一个 ExpertStream）
    // 目的：加载阶段每卡都有活，避免空闲卡被驱动降频到 300 MHz
    if (const char* sp = std::getenv("DSV41_SPLIT")) {
        if (sp[0] == '1') p.expert_split_across_gpus = true;
    }
    // DSV41_GPUS=0 / 0,1 / 1 控制用哪些卡
    {
        const char* gs = std::getenv("DSV41_GPUS");
        p.gpu_devices.clear();
        if (gs == nullptr) {
            p.gpu_devices = {0};
        } else {
            std::string str(gs);
            size_t pos = 0;
            while (pos < str.size()) {
                size_t c = str.find(',', pos);
                if (c == std::string::npos) c = str.size();
                const std::string tok = str.substr(pos, c - pos);
                if (!tok.empty()) p.gpu_devices.push_back(std::atoi(tok.c_str()));
                pos = c + 1;
            }
        }
        std::printf("[GPU] 使用:");
        for (int32_t d : p.gpu_devices) std::printf(" %d", d);
        std::printf("\n");

        // DSV41_ROLE=auto|swap：swap 把「常驻放低带宽」反过来，
        // 用来验证角色划分方向是否正确。
        if (const char* r = std::getenv("DSV41_ZONE_M")) {
            p.resident_zone_m = std::atoi(r);
        }
        if (const char* r = std::getenv("DSV41_RES_HIGH")) {
            p.resident_on_high_bw = (std::atoi(r) != 0);
        }
    }
    p.engram_cache_bytes = 1LL << 30;
    // 常驻池：用掉 GpuWeightStore 之后的剩余显存
    {
        const char* rmb = std::getenv("DSV41_RESIDENT_MB");
        p.expert_resident_bytes = rmb ? (std::atoll(rmb) << 20) : 0;
    }
    return p;
}

void bar(const char* name, double v, double total) {
    const double pct = total > 0 ? v / total * 100.0 : 0.0;
    const int width = static_cast<int>(pct / 2.0);
    std::printf("  %-16s %8.1f ms  %5.1f%%  ", name, v, pct);
    for (int i = 0; i < 50; ++i) std::printf("%c", i < width ? '#' : ' ');
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("open: %s\n", err.c_str());
        return 1;
    }
    Tokenizer tok;
    if (!tok.build(loader, &err)) return 1;
    const int32_t vocab = tok.vocab_size();

    ModelParams p = make_params(vocab);
    Transformer m;
    if (!m.load(loader, p, &err)) {
        std::printf("load: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);

    // 预热：GPU 空闲时核心只有 300 MHz，满载 1935 MHz（6.45 倍差）。
    // 必须跑到频率稳定再开始计时，否则前几层在低频下运行会严重拉高均值。
    //
    // 实测：预热 2 次不够（数据在 4.17 ~ 7.33 秒间跳动），
    // 预热 6 次并等待 3 秒后稳定。
    // 预热直到 GPU 频率稳定。
    //
    // 实测：CMP 40HX 空闲 300 MHz，满载 1935 MHz（6.45 倍）。
    // 升频是渐进的，6 次前向（约 30 秒）后仍有 23% 方差。
    //
    // 做法：反复前向，直到连续两次单次耗时差异 < 3%，或达到上限 20 次。
    std::printf("预热中（等 GPU 升频，最大 20 次前向）...\n");
    double prev_ms = 0.0;
    int warm = 0;
    for (; warm < 20; ++warm) {
        auto wa = Clock::now();
        if (!m.forward_token(0, warm % 8, logits.data(), &err)) return 1;
        auto wb = Clock::now();
        const double cur = ms(wa, wb);
        if (prev_ms > 0.0) {
            const double diff = std::fabs(cur - prev_ms) / prev_ms;
            std::printf("  预热 %d: %.0f ms (变化 %.1f%%)\n", warm + 1, cur,
                        diff * 100.0);
            if (diff < 0.03 && warm >= 4) {
                prev_ms = cur;
                ++warm;
                break;
            }
        } else {
            std::printf("  预热 %d: %.0f ms\n", warm + 1, cur);
        }
        prev_ms = cur;
    }
    std::printf("预热完成（%d 次），开始计时\n\n", warm);

    // 预热期间的 block_profile 累加必须清掉，否则分母还是 N 次
    // 但分子多了 warm 次的量，会把每一段都放大 (warm+N)/N 倍。
    // 这就是之前共享专家显示 845 ms（实际 105 ms）的原因。
    block_profile().reset();

    // ---- 按热度填充热区 ----
    //
    // 必须在计时**之前**做：真实使用时也是先跑若干 token 收集热度，
    // 再把热专家装进常驻池，之后才开始受益。
    // 早期版本放在测量之后，导致「热区 0/xxx、命中 0」。
    {
        const int32_t warmed = m.warm_resident_from_heat();
        std::printf("[热区填充] 装入 %d 个热专家\n", warmed);
        std::printf("%s", m.expert_heat().describe().c_str());
        if (m.resident_pool().ready()) {
            std::printf("%s", m.resident_pool().describe_zones().c_str());
        }
    }

    // 测量：连续 3 次前向，累加
    const int N = 3;
    BlockProfile acc;
    double total = 0;
    double expert = 0;

    for (int r = 0; r < N; ++r) {
        block_profile().reset();
        const double e0 = m.expert_stream().stats().gpu_ms +
                          m.expert_stream().stats().cpu_ms;
        auto a = Clock::now();
        if (!m.forward_token(7, 2 + r, logits.data(), &err)) {
            std::printf("forward: %s\n", err.c_str());
            return 1;
        }
        auto b = Clock::now();
        const double e1 = m.expert_stream().stats().gpu_ms +
                          m.expert_stream().stats().cpu_ms;

        const auto& bp = block_profile();
        acc.mix_ms += bp.mix_ms;
        acc.sinkhorn_ms += bp.sinkhorn_ms;
        acc.hc_pre_ms += bp.hc_pre_ms;
        acc.norm_ms += bp.norm_ms;
        acc.attn_ms += bp.attn_ms;
        acc.hc_post_ms += bp.hc_post_ms;
        acc.moe_ms += bp.moe_ms;
        acc.head_ms += bp.head_ms;
        acc.collapse_ms += bp.collapse_ms;
        acc.attn_qr_ms += bp.attn_qr_ms;
        acc.attn_q_ms += bp.attn_q_ms;
        acc.attn_kv_ms += bp.attn_kv_ms;
        acc.attn_rope_ms += bp.attn_rope_ms;
        acc.attn_write_ms += bp.attn_write_ms;
        acc.attn_comp_ms += bp.attn_comp_ms;
        acc.attn_core_ms += bp.attn_core_ms;
        acc.attn_wo_ms += bp.attn_wo_ms;
        acc.moe_route_ms += bp.moe_route_ms;
        acc.moe_shared_ms += bp.moe_shared_ms;
        acc.moe_experts_ms += bp.moe_experts_ms;

        total += ms(a, b);
        expert += (e1 - e0);
    }



    const double T = total / N;
    // E 用 BlockProfile 的 moe_experts_ms。
    //
    // 原来是 expert_stream().stats().gpu_ms + cpu_ms，
    // 但多卡走 multi_streams_，单流的统计是空的 -> E=0，
    // 于是 mglue 把全部专家耗时吃掉，打印成「黏合 2096 ms」。
    // stats 的值保留在 stderr 里做交叉校验。
    const double E = acc.moe_experts_ms / N;
    std::fprintf(stderr, "[TIMING] experts(bp)=%.1f ms, experts(stats)=%.1f ms\n",
                 E, expert / N);
    const double mix = acc.mix_ms / N;
    const double sink = acc.sinkhorn_ms / N;
    const double hpre = acc.hc_pre_ms / N;
    const double norm = acc.norm_ms / N;
    const double attn = acc.attn_ms / N;
    const double hpost = acc.hc_post_ms / N;
    const double moe = acc.moe_ms / N;
    const double head = acc.head_ms / N;
    const double collapse = acc.collapse_ms / N;
    const double a_qr = acc.attn_qr_ms / N;
    const double a_q = acc.attn_q_ms / N;
    const double a_kv = acc.attn_kv_ms / N;
    const double a_rope = acc.attn_rope_ms / N;
    const double a_write = acc.attn_write_ms / N;
    const double a_comp = acc.attn_comp_ms / N;
    const double a_core = acc.attn_core_ms / N;
    const double a_wo = acc.attn_wo_ms / N;
    const double mroute = acc.moe_route_ms / N;
    const double mshared = acc.moe_shared_ms / N;
    const double mglue = moe - mroute - mshared - E;

    // moe 里除了专家还有路由
    const double moe_route = moe - E;

    // 其余 = 总 - 已计的各段
    const double accounted =
        mix + sink + hpre + norm + attn + hpost + moe + head + collapse;
    const double other = T - accounted;

    std::printf("\n");
    std::printf("=== 单 token 实测拆解（40 层）===\n\n");
    std::printf("总耗时 %.1f ms  (%.2f 秒/token, %.3f tok/s)\n\n", T, T / 1000.0,
                1000.0 / T);

    std::printf("[Block 内各段]\n");
    bar("mHC 系数", mix, T);
    bar("Sinkhorn", sink, T);
    bar("hc_pre", hpre, T);
    bar("rms_norm", norm, T);
    bar("注意力", attn, T);
    std::printf("    其中 qr(wq_a)   %8.1f ms  %5.1f%%\n", a_qr, a_qr / T * 100.0);
    std::printf("    其中 q(wq_b)    %8.1f ms  %5.1f%%\n", a_q, a_q / T * 100.0);
    std::printf("    其中 kv(wkv)    %8.1f ms  %5.1f%%\n", a_kv, a_kv / T * 100.0);
    std::printf("    其中 rope       %8.1f ms  %5.1f%%\n", a_rope, a_rope / T * 100.0);
    std::printf("    其中 kv写入     %8.1f ms  %5.1f%%\n", a_write, a_write / T * 100.0);
    std::printf("    其中 压缩路径   %8.1f ms  %5.1f%%\n", a_comp, a_comp / T * 100.0);
    std::printf("    其中 注意力核心 %8.1f ms  %5.1f%%\n", a_core, a_core / T * 100.0);
    std::printf("    其中 wo         %8.1f ms  %5.1f%%\n", a_wo, a_wo / T * 100.0);
    bar("hc_post", hpost, T);
    std::printf("  ---\n");
    bar("MoE 总计", moe, T);
    std::printf("    其中专家     %8.1f ms  %5.1f%%\n", E, E / T * 100.0);
    std::printf("    其中路由     %8.1f ms  %5.1f%%\n", moe_route,
                moe_route / T * 100.0);
    std::printf("  ---\n");
    bar("以上小计", accounted, T);
    std::printf("    其中路由     %8.1f ms  %5.1f%%\n", mroute, mroute / T * 100.0);
    std::printf("    其中共享专家 %8.1f ms  %5.1f%%\n", mshared, mshared / T * 100.0);
    std::printf("    其中黏合     %8.1f ms  %5.1f%%\n", mglue, mglue / T * 100.0);
    bar("LM head+norm", head, T);
    bar("collapse", collapse, T);
    bar("未计入", other, T);

    // 检查第 0 层的 MoE 权重是否挂 GPU（通过 Transformer 的公有接口）
    std::printf("\n[GPU 状态]\n");
    std::printf("  gpu_store.ready: %d\n", (int)m.gpu_store().ready());
    {
        const auto& st = m.gpu_store().stats();
        for (const auto& d : st) {
            std::printf("  卡 %d: 用 %.0f / %.0f MiB (%.1f%%), %lld 张量\n",
                        d.device, d.used_bytes / 1048576.0,
                        d.total_bytes / 1048576.0,
                        d.total_bytes ? 100.0 * d.used_bytes / d.total_bytes : 0.0,
                        (long long)d.n_tensors);
        }
    }
    std::printf("  expert_stream.ready: %d\n",
                (int)m.expert_stream().ready());
    std::printf("%s", m.expert_stream().describe().c_str());
    // 多流统计汇总：专家实际走 expert_streams，单流的 describe 是空的
    for (size_t si = 0; si < m.multi_stream_count(); ++si) {
        const ExpertStream* es = m.multi_stream(si);
        if (es == nullptr) continue;
        std::printf("  --- 流 %zu ---\n", si);
        std::printf("%s", es->describe().c_str());
    }

    if (m.resident_pool().ready()) {
        std::printf("\n%s", m.resident_pool().describe().c_str());
    }

    std::printf("\n[未计入的部分包括]\n");
    std::printf("  - engram 注入（2 层）\n");
    std::printf("  - LM head (5120->129280)\n");
    std::printf("  - mHC collapse (4x5120->5120)\n");
    std::printf("  - 层间 stream 拷贝、循环开销\n");

    // 单独测 LM head + collapse + engram：用 1 层的对比
    std::printf("\n[对照：非专家部分占比]\n");
    const double non_expert = T - E;
    std::printf("  专家 %.1f ms (%.1f%%), 非专家 %.1f ms (%.1f%%)\n", E,
                E / T * 100.0, non_expert, non_expert / T * 100.0);

    return 0;
}
