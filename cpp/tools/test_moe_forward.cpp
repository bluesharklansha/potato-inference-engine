// ============================================================================
// test_moe_forward.cpp -- MoE 前向自检
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "moe_forward.hpp"
#include "ops.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

double rms(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += double(x) * x;
    return std::sqrt(s / std::max<size_t>(1, v.size()));
}

void test_load(const GgufLoader& loader) {
    MoeWeights w;
    std::string err;
    check(load_moe_weights(loader, 0, &w, &err), "加载 MoE 权重: " + err);
    if (!w.valid()) return;

    check(w.bias.size() == 384, "bias 应为 384");
    check(w.gate_inp.n_in == 5120 && w.gate_inp.n_out == 384,
          "gate_inp 应为 5120 -> 384");

    std::printf("  gate_exps  n_in=%lld n_out=%lld type=%d\n",
                (long long)w.gate_exps.n_in,
                (long long)w.gate_exps.n_out, w.gate_exps.type_id);
    std::printf("  down_exps  n_in=%lld n_out=%lld type=%d\n",
                (long long)w.down_exps.n_in,
                (long long)w.down_exps.n_out, w.down_exps.type_id);

    // 3 维展开：n_out = 2304 * 384 = 884736
    check(w.gate_exps.n_out == 2304LL * 384, "gate_exps n_out 应为 2304*384");
    check(w.up_exps.n_out == 2304LL * 384, "up_exps n_out 应为 2304*384");
    check(w.down_exps.n_out == 5120LL * 384, "down_exps n_out 应为 5120*384");

    // 类型：UD-IQ1_S 的 blk.0 是 IQ1_S
    check(w.gate_exps.type_id == 19, "blk.0 专家应为 IQ1_S(19)");

    // 共享专家是 Q6_K
    check(w.shared.gate.type_id == 14, "共享专家应为 Q6_K(14)");
    check(w.shared.gate.n_in == 5120 && w.shared.gate.n_out == 2304,
          "共享专家 gate 形状");

    std::printf("  bias_vl %s\n", w.bias_vl.empty() ? "缺省" : "存在");
}

void test_slice(const GgufLoader& loader) {
    MoeWeights w;
    std::string err;
    if (!load_moe_weights(loader, 0, &w, &err)) return;

    ExpertWeights e0, e1, e383;
    check(slice_expert(w, 0, &e0, &err), "切专家 0");
    check(slice_expert(w, 1, &e1, &err), "切专家 1");
    check(slice_expert(w, 383, &e383, &err), "切专家 383");

    check(e0.gate.n_out == 2304, "专家 0 gate n_out 应为 2304");
    check(e0.down.n_in == 2304 && e0.down.n_out == 5120,
          "专家 0 down 应为 2304 -> 5120");

    // 单专家 gate 字节 = 2304 * 5120 / 256 * 50 = 2,304,000
    check(e0.gate.total_bytes() == 2304000,
          "专家 0 gate 字节应为 2,304,000，实际 " +
              std::to_string(e0.gate.total_bytes()));

    // 专家间指针应递增且间隔等于单专家字节
    const int64_t d01 = e1.gate.data - e0.gate.data;
    check(d01 == 2304000, "专家 0->1 偏移应为 2304000，实际 " +
                              std::to_string(d01));
    const int64_t d0383 = e383.gate.data - e0.gate.data;
    check(d0383 == 383LL * 2304000,
          "专家 0->383 偏移应为 383*2304000，实际 " + std::to_string(d0383));

    // 越界
    ExpertWeights bad;
    check(!slice_expert(w, 384, &bad, &err), "专家 384 应越界");
    check(!slice_expert(w, -1, &bad, &err), "专家 -1 应越界");
}

void test_expert_forward(const GgufLoader& loader) {
    MoeWeights w;
    std::string err;
    if (!load_moe_weights(loader, 0, &w, &err)) return;

    MoeParams p;
    MoeWorkspace ws;
    ws.reserve(p);

    // 用共享专家（Q6_K，比 IQ1_S 精确）测 expert_forward
    std::vector<float> x(5120);
    for (int i = 0; i < 5120; ++i)
        x[static_cast<size_t>(i)] =
            static_cast<float>(((i * 29) % 97) - 48) * 0.01f;

    std::vector<float> out(5120, 0.0f);
    check(expert_forward(w.shared, p, x.data(), &ws, out.data(), &err),
          "共享专家前向: " + err);

    const double r = rms(out);
    std::printf("  共享专家输出 RMS = %.4f\n", r);
    check(r > 1e-6 && r < 1e3, "共享专家 RMS 应在合理范围");
    check(std::isfinite(r), "共享专家输出应有限");
}

void test_moe_forward(const GgufLoader& loader) {
    MoeWeights w;
    std::string err;
    if (!load_moe_weights(loader, 0, &w, &err)) return;

    MoeParams p;
    MoeWorkspace ws;

    std::vector<float> x(5120);
    for (int i = 0; i < 5120; ++i)
        x[static_cast<size_t>(i)] =
            static_cast<float>(((i * 17) % 89) - 44) * 0.01f;
    std::printf("  输入 RMS = %.4f\n", rms(x));

    std::vector<float> out(5120, 0.0f);
    check(moe_forward_token(w, p, x.data(), &ws, out.data(), &err),
          "MoE 前向: " + err);

    const double r = rms(out);
    std::printf("  MoE 输出 RMS = %.4f\n", r);
    check(std::isfinite(r), "MoE 输出应有限");
    check(r > 1e-6 && r < 1e3, "MoE 输出 RMS 应在合理范围");

    // 不同输入应产出不同输出
    std::vector<float> x2 = x;
    for (auto& v : x2) v = -v;
    std::vector<float> out2(5120, 0.0f);
    check(moe_forward_token(w, p, x2.data(), &ws, out2.data(), &err),
          "第二次前向");

    int diff = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != out2[i]) ++diff;
    }
    check(diff > 4000, "不同输入应有不同输出，实际只有 " +
                           std::to_string(diff) + " 项不同");

    // 确定性
    std::vector<float> out3(5120, 0.0f);
    MoeWorkspace ws2;
    check(moe_forward_token(w, p, x.data(), &ws2, out3.data(), &err),
          "第三次前向");
    int d2 = 0;
    for (size_t i = 0; i < out.size(); ++i) if (out[i] != out3[i]) ++d2;
    check(d2 == 0, "同输入应同输出，失配 " + std::to_string(d2));
}

void test_route_consistency(const GgufLoader& loader) {
    // gate 输出的 logits 量级应合理，且路由确实选出 6 个不同专家
    MoeWeights w;
    std::string err;
    if (!load_moe_weights(loader, 0, &w, &err)) return;

    MoeParams p;
    MoeWorkspace ws;
    ws.reserve(p);

    std::vector<float> x(5120);
    for (int i = 0; i < 5120; ++i)
        x[static_cast<size_t>(i)] =
            static_cast<float>(((i * 7) % 53) - 26) * 0.01f;

    check(matvec_quant(w.gate_inp, x.data(), ws.gate_logits.data(),
                       &ws.row_buf),
          "gate matvec");

    float mn = ws.gate_logits[0], mx = ws.gate_logits[0];
    for (float v : ws.gate_logits) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    std::printf("  gate logits 范围 [%.4f, %.4f]\n", mn, mx);
    check(std::isfinite(mn) && std::isfinite(mx), "logits 应有限");

    RouteConfig rc;
    rc.n_used = 6;
    RouteResult r = route_token(ws.gate_logits.data(), 384, w.bias.data(), rc);
    check(static_cast<int>(r.experts.size()) == 6, "应选 6 个专家");

    // 专家应互不相同
    bool distinct = true;
    for (size_t i = 0; i < r.experts.size(); ++i)
        for (size_t j = i + 1; j < r.experts.size(); ++j)
            if (r.experts[i] == r.experts[j]) distinct = false;
    check(distinct, "选出的专家应互不相同");

    // 权重和应为 route_scale=1.5
    double sum = 0;
    for (float wv : r.weights) sum += wv;
    check(std::fabs(sum - 1.5) < 1e-4,
          "权重和应为 1.5，实际 " + std::to_string(sum));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("用法: %s <part1.gguf> [part2 ...]\n", argv[0]);
        return 2;
    }
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    std::printf("=== MoE 前向自检 ===\n\n");

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("加载失败: %s\n", err.c_str());
        return 1;
    }

    std::printf("[load]\n");             test_load(loader);
    std::printf("[slice]\n");            test_slice(loader);
    std::printf("[expert forward]\n");   test_expert_forward(loader);
    std::printf("[moe forward]\n");      test_moe_forward(loader);
    std::printf("[route consistency]\n");test_route_consistency(loader);

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
