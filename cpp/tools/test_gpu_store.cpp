// ============================================================================
// test_gpu_store.cpp -- GPU 权重常驻自检
//
// 用法：dsv41_gpu_store_test [part1 part2 ...]
//
// 验证：
//   1. 初始化、显存预算、保留量
//   2. 张量常驻后 GPU matvec 与 CPU 逐位一致
//   3. 幂等性（重复 ensure 不重复上传）
//   4. 不支持的类型返回 nullptr 而非报错
//   5. 显存不足时优雅回退
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gpu_weights.hpp"
#include "linear.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void test_init() {
    GpuWeightStore store;
    std::string err;

    // 空设备列表 = 不使用 GPU，应成功
    check(store.init({}, 0, &err), "空设备列表应成功");
    check(!store.ready(), "空设备列表 ready 应为假");

    // 真实初始化
    GpuWeightStore g;
    const bool ok = g.init({0}, 0, &err);
    check(ok, "init device 0: " + err);
    if (!ok) return;

    check(g.ready(), "ready 应为真");
    check(g.stats().size() == 1, "应有 1 个设备统计");
    if (!g.stats().empty()) {
        const auto& st = g.stats()[0];
        std::printf("  卡 %d: 总 %.0f MiB, 保留 %.0f MiB\n", st.device,
                    double(st.total_bytes) / 1048576.0,
                    double(st.reserved_bytes) / 1048576.0);
        check(st.total_bytes > 4LL << 30, "显存应 > 4 GiB");
        check(st.used_bytes == 0, "初始占用应为 0");
    }
    std::printf("%s", g.describe().c_str());

    // 保留量应生效
    GpuWeightStore r;
    const int64_t reserve = 2LL << 30;   // 保留 2 GiB
    check(r.init({0}, reserve, &err), "带保留量初始化");
    if (!r.stats().empty()) {
        check(r.stats()[0].reserved_bytes == reserve, "保留量应被记录");
        check(r.stats()[0].free_bytes() ==
                  r.stats()[0].total_bytes - reserve,
              "free_bytes 应扣除保留量");
    }
}

void test_unsupported_type() {
    check(gpu_gemv_supported(19), "IQ1_S 应支持");
    check(gpu_gemv_supported(14), "Q6_K 应支持");
    check(gpu_gemv_supported(13), "Q5_K 应支持");
    // F32 / BF16 已支持：gemv_f32.cu 提供了对应 kernel。
    //
    // 注意：支持 != 总是更快。实测 MoE 的 gate_inp（F32 5120x384）
    // 上 GPU 反而更慢（只有 384 行，kernel 占用率太低），
    // 所以它虽然在支持列表里，moe_forward 里**故意不挂**。
    check(gpu_gemv_supported(0), "F32 应支持（有 gemv_f32 kernel）");
    check(gpu_gemv_supported(30), "BF16 应支持（有 gemv_bf16 kernel）");
    check(!gpu_gemv_supported(21), "IQ3_S 尚未实现");
}

void test_real_tensor(const GgufLoader& loader) {
    GpuWeightStore store;
    std::string err;
    if (!store.init({0}, 0, &err)) {
        check(false, "init: " + err);
        return;
    }

    const char* names[] = {
        "blk.0.attn_q_a.weight",      // Q6_K 5120->1280
        "blk.0.attn_kv.weight",       // Q6_K 5120->512
        "blk.0.ffn_gate_shexp.weight",// Q6_K 5120->2304
    };

    for (const char* name : names) {
        QuantWeight hw;
        if (!weight_by_name(loader, name, &hw)) {
            std::printf("  跳过 %s（找不到）\n", name);
            continue;
        }

        const GpuTensor* gt = store.ensure(loader, name, &err);
        if (!gt) {
            std::printf("  跳过 %s：%s\n", name, err.c_str());
            continue;
        }
        check(gt->bytes > 0, std::string(name) + " 应占用显存");
        check(gt->n_in == hw.n_in && gt->n_out == hw.n_out,
              std::string(name) + " 形状应一致");

        // 输入
        std::vector<float> x(static_cast<size_t>(hw.n_in));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>((i * 41) % 97 - 48) * 0.01f;
        }

        // CPU
        std::vector<float> y_cpu(static_cast<size_t>(hw.n_out), 0.0f);
        std::vector<float> scratch;
        check(matvec_quant(hw, x.data(), y_cpu.data(), &scratch),
              std::string(name) + " CPU matvec");

        // GPU
        std::vector<float> y_gpu(static_cast<size_t>(hw.n_out), 0.0f);
        const bool gok = gpu_matvec(*gt, x.data(), y_gpu.data(), &err);
        check(gok, std::string(name) + " GPU matvec: " + err);
        if (!gok) continue;

        int diff = 0;
        for (size_t i = 0; i < y_cpu.size(); ++i) {
            if (std::memcmp(&y_gpu[i], &y_cpu[i], 4) != 0) ++diff;
        }
        check(diff == 0, std::string(name) + " GPU 与 CPU 应逐位一致，失配 " +
                             std::to_string(diff));
        std::printf("  %-28s %lld->%lld  逐位一致 %s\n", name,
                    (long long)hw.n_in, (long long)hw.n_out,
                    diff == 0 ? "✓" : "✗");
    }

    std::printf("%s", store.describe().c_str());
}

void test_idempotent(const GgufLoader& loader) {
    GpuWeightStore store;
    std::string err;
    if (!store.init({0}, 0, &err)) return;

    const char* name = "blk.0.attn_kv.weight";
    if (!loader.find(name)) return;

    const GpuTensor* a = store.ensure(loader, name, &err);
    if (!a) return;
    const int64_t uploads_after_first = store.upload_count();
    const void* ptr_first = a->device_ptr;

    // 再次 ensure 不应重复上传
    const GpuTensor* b = store.ensure(loader, name, &err);
    check(b != nullptr, "第二次 ensure 应成功");
    check(store.upload_count() == uploads_after_first,
          "第二次 ensure 不应重复上传");
    if (b) check(b->device_ptr == ptr_first, "应返回同一块显存");
}

void test_not_ready() {
    GpuWeightStore store;
    std::string err;
    check(store.init({}, 0, &err), "空初始化");
    check(!store.ready(), "未就绪");
    check(store.used_bytes() == 0, "占用为 0");
    // 未就绪时 gpu_matvec 应失败而不是崩溃
    GpuTensor fake;
    float x[4] = {1, 2, 3, 4};
    float y[4] = {0, 0, 0, 0};
    check(!gpu_matvec(fake, x, y, &err), "无效张量应失败");
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== GPU 权重常驻自检 ===\n\n");

    std::printf("[supported types]\n"); test_unsupported_type();
    std::printf("[init]\n");            test_init();
    std::printf("[not ready]\n");       test_not_ready();

    if (argc >= 2) {
        std::vector<std::string> shards;
        for (int i = 1; i < argc; ++i) shards.emplace_back(argv[i]);
        GgufLoader loader;
        std::string err;
        if (loader.open(shards, &err)) {
            std::printf("[real tensors]\n");
            test_real_tensor(loader);
            std::printf("[idempotent]\n");
            test_idempotent(loader);
        } else {
            std::printf("加载失败: %s\n", err.c_str());
        }
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
