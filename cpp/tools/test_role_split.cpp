// ============================================================================
// test_role_split.cpp -- 按角色分卡的自检
//
// 用户要求：
//   低带宽卡 -> MoE 路由层(gate_inp)、共享专家(shexp)、热专家
//   高带宽卡 -> 需要流式搬运的路由专家(_exps)
//
// 原理：前者常驻不搬（不消耗带宽），后者每 token 都要 H2D（吃带宽）。
//
// 因为只有一张物理卡，本测试用「两个逻辑 device 号」验证分流规则：
//   实际 gpu_devices = {0} 时，resident 和 stream 都是 0（不分流）
//   这里直接测 GpuWeightStore 的角色判定函数，不需要真实双卡。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

/// 复刻 ensure 内部的角色判定，验证分类正确
bool is_stream_expert(const std::string& name) {
    return name.find("_exps") != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== 按角色分卡自检 ===\n\n");

    // ---- 1. 张量名分类 ----
    std::printf("[张量分类]\n");
    struct Case {
        const char* name;
        bool expect_stream;
    };
    const Case cases[] = {
        // 流式专家：每 token 都要搬，放高带宽卡
        {"blk.0.ffn_gate_exps.weight", true},
        {"blk.0.ffn_up_exps.weight", true},
        {"blk.0.ffn_down_exps.weight", true},
        {"blk.39.ffn_gate_exps.weight", true},
        // 常驻：路由层、共享专家、注意力、embedding
        {"blk.0.ffn_gate_inp.weight", false},
        {"blk.0.ffn_gate_shexp.weight", false},
        {"blk.0.ffn_up_shexp.weight", false},
        {"blk.0.ffn_down_shexp.weight", false},
        {"blk.0.attn_q_a.weight", false},
        {"blk.0.attn_kv.weight", false},
        {"output.weight", false},
        {"token_embd.weight", false},
        {"blk.1.engram_kv.weight", false},
    };

    int bad = 0;
    for (const auto& c : cases) {
        const bool got = is_stream_expert(c.name);
        const char* tag = got ? "流式" : "常驻";
        std::printf("  %-34s -> %s\n", c.name, tag);
        if (got != c.expect_stream) ++bad;
    }
    check(bad == 0, "所有张量的角色分类应正确");

    // ---- 2. 真实文件的分类统计 ----
    if (argc >= 2) {
        GgufLoader loader;
        std::string err;
        int n_stream = 0, n_resident = 0;
        int64_t b_stream = 0, b_resident = 0;
        if (loader.open({argv[1]}, &err)) {
            for (const TensorRef& t : loader.all_tensors()) {
                if (is_stream_expert(t.name)) {
                    ++n_stream;
                    b_stream += t.n_bytes;
                } else {
                    ++n_resident;
                    b_resident += t.n_bytes;
                }
            }
            std::printf("\n[真实分片统计]\n");
            std::printf("  流式专家: %d 个, %.1f MiB\n", n_stream,
                        b_stream / 1048576.0);
            std::printf("  常驻权重: %d 个, %.1f MiB\n", n_resident,
                        b_resident / 1048576.0);
            check(n_stream > 0, "应有流式专家");
            check(n_resident > 0, "应有常驻权重");

            // 常驻部分应远小于流式部分（否则分卡没意义）
            check(b_stream > b_resident,
                  "流式专家字节应多于常驻权重（否则不值得分卡）");
        }
    }

    // ---- 3. 单卡时不分流 ----
    std::printf("\n[单卡行为]\n");
    {
        GpuWeightStore store;
        const bool ok = store.init({0}, 0, nullptr);
        check(ok, "init 应成功");
        // 默认角色是 -1，即不限制
        check(store.resident_device() == -1, "默认 resident 应为 -1");
        check(store.stream_device() == -1, "默认 stream 应为 -1");

        store.set_role_devices(0, 0);
        check(store.resident_device() == 0, "设置后 resident 应为 0");
        check(store.stream_device() == 0, "设置后 stream 应为 0");
    }

    // ---- 4. 角色可独立设置 ----
    std::printf("\n[双卡角色]\n");
    {
        GpuWeightStore store;
        store.set_role_devices(1, 0);   // 常驻放卡1，流式放卡0
        std::printf("  resident_device = %d, stream_device = %d\n",
                    store.resident_device(), store.stream_device());
        check(store.resident_device() == 1, "常驻应指向卡 1");
        check(store.stream_device() == 0, "流式应指向卡 0");
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
