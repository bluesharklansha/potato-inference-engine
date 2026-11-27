// ============================================================================
// test_loader.cpp —— 用真实 GGUF 分片验证加载器与专家切片
//
// 用法：
//   dsv41_load_test <part1> <part2> <part3> <part4> [part5]
//
// 这个程序会实际 mmap 数百 GiB 的文件，验证：
//   1. 分片头解析、张量索引
//   2. 专家切片指针是否落在映射范围内（不越界）
//   3. 切片字节数与 Python 侧解析结果是否一致
//   4. 五个分片都能正常访问（对应前五级存储）
//
// 不做推理——推理需要 CUDA kernel，那是下一步。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "expert_slice.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

/// 检查一块内存是否可读（读第一个与最后一个字节）。
///
/// mmap 的页面是按需调页的，真正触碰才会触发 IO。
/// 这里刻意读首尾字节，等于强制触发两次缺页，
/// 从而验证该区间确实映射成功。
bool touch(const uint8_t* p, int64_t n) {
    if (!p || n <= 0) return false;
    volatile uint8_t a = p[0];
    volatile uint8_t b = p[n - 1];
    (void)a;
    (void)b;
    return true;
}

const char* part_name(int i) {
    switch (i) {
        case 0: return "gate";
        case 1: return "up";
        default: return "down";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("用法: %s <part1> <part2> [part3 ...]\n", argv[0]);
        return 2;
    }

    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);

    std::printf("=== GGUF 加载测试 ===\n");
    std::printf("分片数 %zu\n", shards.size());

    GgufLoader loader;
    std::string err;
    if (!loader.open(shards, &err)) {
        std::printf("打开失败: %s\n", err.c_str());
        return 1;
    }

    const auto& st = loader.stats();
    std::printf("\n[索引]\n");
    std::printf("  成功分片 %d  张量 %d  张量总字节 %.2f GiB\n",
                st.n_shards, st.n_tensors,
                static_cast<double>(st.total_tensor_bytes) / (1ll << 30));
    for (const auto& kv : st.bytes_by_type) {
        std::printf("  %-10s %9.2f GiB\n",
                    ggml_type_name(static_cast<GgmlType>(kv.first)),
                    static_cast<double>(kv.second) / (1ll << 30));
    }
    if (!st.missing_shards.empty()) {
        std::printf("  缺失分片:");
        for (auto i : st.missing_shards) std::printf(" %d", i);
        std::printf("\n");
    }

    // ---- 元数据核对 ----
    std::printf("\n[元数据]\n");
    const int64_t n_layers = loader.meta_int("deepseek41.block_count", -1);
    const int64_t n_experts = loader.meta_int("deepseek41.expert_count", -1);
    const int64_t n_used = loader.meta_int("deepseek41.expert_used_count", -1);
    std::printf("  层数 %lld  专家 %lld  激活 %lld\n",
                static_cast<long long>(n_layers),
                static_cast<long long>(n_experts),
                static_cast<long long>(n_used));
    check(n_layers == 40, "层数应为 40");
    check(n_experts == 384, "专家数应为 384");
    check(n_used == 6, "激活专家数应为 6");

    // ---- 专家切片 ----
    std::printf("\n[专家切片]\n");
    ExpertSlicer slicer(loader);
    std::printf("  有专家的层 %d / %lld\n",
                slicer.expert_layer_count(),
                static_cast<long long>(n_layers));
    std::printf("%s", slicer.describe().c_str());

    check(slicer.expert_layer_count() > 0, "应至少有一层含专家");

    // 找到第一个有专家的层
    int32_t first = -1;
    for (int32_t l = 0; l < static_cast<int32_t>(n_layers); ++l) {
        if (slicer.has_layer(l)) { first = l; break; }
    }
    check(first >= 0, "找不到含专家的层");

    if (first >= 0) {
        const int32_t n_e = slicer.expert_count(first);
        std::printf("\n  首层 blk.%d 专家数 %d\n", first, n_e);
        check(n_e == 384, "首层专家数应为 384");

        const int64_t per = slicer.expert_bytes(first);
        std::printf("  单专家总字节 %lld (%.3f MB)\n",
                    static_cast<long long>(per),
                    static_cast<double>(per) / 1e6);
        // 实测 IQ1_S：6,912,000 B
        check(per == 6912000,
              "单专家字节应为 6,912,000，实际 " + std::to_string(per));

        // 逐专家验证切片可访问且地址递增
        std::printf("\n  抽查专家切片可读性\n");
        const int32_t probes[] = {0, 1, 127, 191, 383};
        const uint8_t* prev_gate = nullptr;
        int ok_cnt = 0;
        for (int32_t e : probes) {
            if (e >= n_e) continue;
            ExpertTensors t = slicer.slice(first, e);
            bool all = t.gate.valid() && t.up.valid() && t.down.valid();
            check(all, "专家 " + std::to_string(e) + " 切片无效");

            if (all) {
                bool r = touch(t.gate.ptr, t.gate.bytes) &&
                         touch(t.up.ptr, t.up.bytes) &&
                         touch(t.down.ptr, t.down.bytes);
                check(r, "专家 " + std::to_string(e) + " 切片不可读");

                // 指针必须单调递增（专家连续排列）
                if (prev_gate) {
                    check(t.gate.ptr > prev_gate,
                          "专家 " + std::to_string(e) + " 指针未递增");
                }
                prev_gate = t.gate.ptr;

                check(t.gate.bytes == 2304000,
                      "gate 切片字节应为 2,304,000，实际 " +
                          std::to_string(t.gate.bytes));
                ++ok_cnt;
            }
        }
        std::printf("    可读 %d / 5\n", ok_cnt);

        // 总数核对：384 专家 × 6,912,000 = 2,654,208,000 = 实测每层字节
        const int64_t layer_total = per * n_e;
        std::printf("  一层专家总字节 %lld (%.2f GB)\n",
                    static_cast<long long>(layer_total),
                    static_cast<double>(layer_total) / 1e9);
        check(layer_total == 2654208000LL,
              "单层专家总字节应为 2,654,208,000，实际 " +
                  std::to_string(layer_total));
    }

    // ---- 五个分片都可达（对应前五级存储）----
    std::printf("\n[分片可达性]\n");
    for (size_t i = 0; i < loader.shards().size(); ++i) {
        const auto& s = loader.shards()[i];
        std::printf("  part%zu  split.no=%-3d %9.2f GiB  %s\n",
                    i + 1, s.split_no,
                    static_cast<double>(s.size) / (1ll << 30),
                    s.size > 0 ? "OK" : "MISSING");
    }

    // 每个分片至少能通过某个张量读到数据
    std::printf("\n  各分片数据抽样:\n");
    int reachable = 0;
    for (size_t i = 0; i < loader.shards().size(); ++i) {
        if (loader.shards()[i].size == 0) continue;
        // 找该分片里任意一个张量并触碰
        const TensorRef* hit = nullptr;
        // 用一层专家的张量覆盖前几个分片；part5 的 engram 单独找
        const char* cands[] = {"per_layer_token_embd.weight",
                               "output.weight",
                               "token_embd.weight",
                               "blk.0.ffn_gate_exps.weight",
                               "blk.20.ffn_gate_exps.weight"};
        for (const char* c : cands) {
            const TensorRef* t = loader.find(c);
            if (t && t->split_index == static_cast<int32_t>(i)) { hit = t; break; }
        }
        if (!hit) {
            // 退一步：扫全部张量找本分片第一个
            for (int32_t l = 0; l < static_cast<int32_t>(n_layers) && !hit; ++l) {
                for (int32_t e = 0; e < 384 && !hit; ++e) {
                    (void)e;
                    break;
                }
                const std::string nm = "blk." + std::to_string(l) +
                                       ".ffn_gate_exps.weight";
                const TensorRef* t = loader.find(nm);
                if (t && t->split_index == static_cast<int32_t>(i)) hit = t;
            }
        }
        if (hit) {
            const uint8_t* p = loader.data(*hit);
            const bool r = touch(p, hit->n_bytes);
            std::printf("    part%zu <- %s  %s\n", i + 1, hit->name.c_str(),
                        r ? "可读" : "不可读");
            if (r) ++reachable;
            check(r, "分片 " + std::to_string(i) + " 数据不可读");
        } else {
            std::printf("    part%zu <- (无张量命中，跳过)\n", i + 1);
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
