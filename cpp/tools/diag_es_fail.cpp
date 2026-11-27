// 直接测 ExpertStream::forward_gpu 的失败原因
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "expert_stream.hpp"
#include "gguf_loader.hpp"
#include "linear.hpp"

using namespace dsv41;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 2;

    GgufLoader loader;
    std::string err;
    if (!loader.open({argv[1], argv[2]}, &err)) return 1;

    QuantWeight gate, up, down;
    if (!weight_by_name(loader, "blk.0.ffn_gate_exps.weight", &gate)) return 1;
    if (!weight_by_name(loader, "blk.0.ffn_up_exps.weight", &up)) return 1;
    if (!weight_by_name(loader, "blk.0.ffn_down_exps.weight", &down)) return 1;

    // 各张量单专家字节
    const int64_t gb = gate.total_bytes() / 384;
    const int64_t ub = up.total_bytes() / 384;
    const int64_t db = down.total_bytes() / 384;
    std::printf("单专家字节: gate=%lld up=%lld down=%lld  max=%lld\n",
                (long long)gb, (long long)ub, (long long)db,
                (long long)std::max(gb, std::max(ub, db)));
    std::printf("down 行字节=%lld  n_out/384=%lld\n",
                (long long)down.row_bytes(),
                (long long)(down.n_out / 384));

    ExpertStream es;
    // 试几个槽位大小，看哪个能让所有专家都成功
    for (int64_t mb : {4, 8, 16, 32}) {
        ExpertStream t;
        std::string e;
        if (!t.init(0, mb << 20, &e)) {
            std::printf("\n槽位 %2lld MiB: init 失败 (%s)\n", (long long)mb,
                        e.c_str());
            continue;
        }
        std::printf("\n=== 槽位 %lld MiB ===\n", (long long)mb);

        std::vector<float> x(5120, 0.1f);
        std::vector<float> out(5120, 0.0f);

        int ok_cnt = 0, fail_cnt = 0;
        std::string first_err;
        for (int e2 = 0; e2 < 6; ++e2) {
            std::string fe;
            if (t.forward(gate, up, down, e2, x.data(), out.data(), 5120, 2304,
                          10.0f, 384, &fe)) {
                ++ok_cnt;
            } else {
                ++fail_cnt;
                if (first_err.empty()) first_err = fe;
            }
        }
        std::printf("  成功 %d, 失败 %d", ok_cnt, fail_cnt);
        if (!first_err.empty()) std::printf("  首个错误: %s", first_err.c_str());
        std::printf("\n");

        // 统计
        const auto& st = t.stats();
        std::printf("  stats: gpu=%lld cpu=%lld\n",
                    (long long)st.gpu_experts, (long long)st.cpu_experts);
    }
    return 0;
}
