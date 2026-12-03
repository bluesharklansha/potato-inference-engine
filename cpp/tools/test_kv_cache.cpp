// ============================================================================
// test_kv_cache.cpp -- KV 缓存自检
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "kv_cache.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void fill_pattern(float* v, int32_t n, float base) {
    for (int32_t i = 0; i < n; ++i)
        v[i] = base + static_cast<float>(i % 7) * 0.01f;
}

void test_init() {
    LayerKvCache c;
    std::string err;

    // 真实参数：window=128, head_dim=512, ratio=2
    check(c.init(128, 512, 2, 1000, KvDtype::F32, &err),
          "init 应成功: " + err);
    check(c.ready(), "ready 应为真");
    check(c.compress_ratio() == 2, "ratio 应为 2");

    // head_dim 必须是 32 的倍数
    LayerKvCache c2;
    check(!c2.init(128, 500, 2, 100, KvDtype::F32, &err),
          "head_dim=500 应被拒绝");
    check(!c2.init(128, 512, -1, 100, KvDtype::F32, &err),
          "负 ratio 应被拒绝");

    // ratio=0（纯滑窗层）不应分配压缩缓存
    LayerKvCache c3;
    check(c3.init(128, 512, 0, 0, KvDtype::F32, &err), "ratio=0 应成功");
    check(c3.bytes() == 128LL * 512 * 4,
          "ratio=0 时只有滑窗，应为 262144 字节，实际 " +
              std::to_string(c3.bytes()));
}

void test_window_roundtrip() {
    LayerKvCache c;
    std::string err;
    check(c.init(8, 32, 0, 0, KvDtype::F32, &err), "init");

    std::vector<float> kv(32), get(32, 0.0f);
    fill_pattern(kv.data(), 32, 1.0f);

    // 写 pos=3，应落在 slot 3
    check(c.write_window(3, kv.data()), "write_window 应成功");
    check(c.read_window(3, get.data()), "read_window 应成功");
    for (int i = 0; i < 32; ++i) {
        check(get[static_cast<size_t>(i)] == kv[static_cast<size_t>(i)],
              "pos=3 slot=3 值不符");
    }

    // 未写过的槽应全零
    std::vector<float> zero(32, 9.0f);
    check(c.read_window(0, zero.data()), "read slot 0");
    bool all_zero = true;
    for (float v : zero) if (v != 0.0f) all_zero = false;
    check(all_zero, "未写入的槽应为 0");
}

void test_ring_wrap() {
    LayerKvCache c;
    std::string err;
    check(c.init(4, 32, 0, 0, KvDtype::F32, &err), "init window=4");

    std::vector<float> kv(32), get(32, 0.0f);

    // pos 0..3 填满
    for (int p = 0; p < 4; ++p) {
        fill_pattern(kv.data(), 32, static_cast<float>(p) * 10.0f);
        c.write_window(p, kv.data());
    }
    // slot p 应保存 pos p
    for (int p = 0; p < 4; ++p) {
        c.read_window(p, get.data());
        check(std::fabs(get[0] - static_cast<float>(p) * 10.0f) < 1e-6f,
              "slot " + std::to_string(p) + " 应存 pos " + std::to_string(p));
    }

    // pos=4 回绕到 slot 0
    fill_pattern(kv.data(), 32, 40.0f);
    c.write_window(4, kv.data());
    c.read_window(0, get.data());
    check(std::fabs(get[0] - 40.0f) < 1e-6f, "pos=4 应覆盖 slot 0");

    // pos=7 回绕到 slot 3
    fill_pattern(kv.data(), 32, 70.0f);
    c.write_window(7, kv.data());
    c.read_window(3, get.data());
    check(std::fabs(get[0] - 70.0f) < 1e-6f, "pos=7 应覆盖 slot 3");

    // 越界 slot 应失败
    check(!c.read_window(-1, get.data()), "负 slot 应失败");
    check(!c.read_window(4, get.data()), "slot=window_size 应失败");
}

void test_i8_precision() {
    LayerKvCache c;
    std::string err;
    check(c.init(4, 32, 0, 0, KvDtype::I8, &err), "init int8");

    std::vector<float> kv(32), get(32, 0.0f);
    fill_pattern(kv.data(), 32, 1.0f);
    c.write_window(0, kv.data());
    c.read_window(0, get.data());

    // int8 每块 32 个共用一个 scale，误差应在 1/127 量级
    float max_err = 0.0f;
    for (int i = 0; i < 32; ++i) {
        max_err = std::max(max_err, std::fabs(get[static_cast<size_t>(i)] -
                                              kv[static_cast<size_t>(i)]));
    }
    check(max_err < 0.02f, "int8 误差应 < 0.02，实际 " +
                               std::to_string(max_err));

    // 占用应约为 fp32 的 1/4
    const double ratio = static_cast<double>(c.bytes()) / (4.0 * 32.0 * 4.0);
    check(ratio < 0.30, "int8 占用应小于 fp32 的 30%，实际 " +
                            std::to_string(ratio * 100) + "%");
}

void test_i4_precision() {
    LayerKvCache c;
    std::string err;
    check(c.init(4, 32, 0, 0, KvDtype::I4, &err), "init int4");

    std::vector<float> kv(32), get(32, 0.0f);
    fill_pattern(kv.data(), 32, 1.0f);
    c.write_window(0, kv.data());
    c.read_window(0, get.data());

    float max_err = 0.0f;
    for (int i = 0; i < 32; ++i) {
        max_err = std::max(max_err, std::fabs(get[static_cast<size_t>(i)] -
                                              kv[static_cast<size_t>(i)]));
    }
    // int4 只有 15 档
    check(max_err < 0.20f, "int4 误差应 < 0.20，实际 " +
                               std::to_string(max_err));

    const double ratio = static_cast<double>(c.bytes()) / (4.0 * 32.0 * 4.0);
    check(ratio < 0.18, "int4 占用应小于 fp32 的 18%，实际 " +
                            std::to_string(ratio * 100) + "%");
}

void test_compress() {
    LayerKvCache c;
    std::string err;
    check(c.init(8, 32, 2, 100, KvDtype::F32, &err), "init ratio=2");

    std::vector<float> lat(32), get(32, 0.0f);
    fill_pattern(lat.data(), 32, 5.0f);
    check(c.write_compress(10, lat.data()), "write_compress 应成功");
    check(c.filled_positions() == 11, "filled 应为 11，实际 " +
                                          std::to_string(c.filled_positions()));

    check(c.read_compress(10, get.data()), "read_compress 应成功");
    for (int i = 0; i < 32; ++i) {
        check(get[static_cast<size_t>(i)] == lat[static_cast<size_t>(i)],
              "compress 值不符");
    }

    // 越界
    check(!c.write_compress(100, lat.data()), "group=max_positions 应失败");
    check(!c.write_compress(-1, lat.data()), "负 group 应失败");
    check(!c.read_compress(50, get.data()), "未写入的 group 应失败");

    // ratio=0 时压缩接口应失败
    LayerKvCache c2;
    c2.init(8, 32, 0, 0, KvDtype::F32, &err);
    check(!c2.write_compress(0, lat.data()), "ratio=0 时 write_compress 应失败");
}

void test_set_dtype() {
    LayerKvCache c;
    std::string err;
    check(c.init(4, 32, 2, 10, KvDtype::F32, &err), "init fp32");

    std::vector<float> kv(32), lat(32), get(32, 0.0f);
    fill_pattern(kv.data(), 32, 2.0f);
    fill_pattern(lat.data(), 32, 3.0f);

    c.write_window(0, kv.data());
    c.write_window(2, kv.data());
    c.write_compress(0, lat.data());

    const int64_t before = c.bytes();

    // 降到 int8
    check(c.set_dtype(KvDtype::I8), "set_dtype 应成功");
    check(c.dtype() == KvDtype::I8, "dtype 应为 int8");
    check(c.bytes() < before, "int8 占用应小于 fp32");

    // 数据应保留（有损）
    c.read_window(0, get.data());
    float max_err = 0.0f;
    for (int i = 0; i < 32; ++i) {
        max_err = std::max(max_err, std::fabs(get[static_cast<size_t>(i)] -
                                              kv[static_cast<size_t>(i)]));
    }
    check(max_err < 0.05f, "降精度后数据应基本保留，误差 " +
                               std::to_string(max_err));

    c.read_compress(0, get.data());
    check(std::fabs(get[0] - lat[0]) < 0.05f, "压缩 latent 应保留");

    // 同 dtype 切换应无操作
    const int64_t b2 = c.bytes();
    check(c.set_dtype(KvDtype::I8), "重复设置应成功");
    check(c.bytes() == b2, "重复设置不应改变占用");
}

void test_e4m3() {
    LayerKvCache c;
    std::string err;
    check(c.init(4, 32, 0, 0, KvDtype::E4M3, &err), "init e4m3");
    check(c.dtype() == KvDtype::E4M3, "dtype 应为 E4M3");

    std::vector<float> kv(32), get(32, 0.0f);
    fill_pattern(kv.data(), 32, 1.0f);
    c.write_window(0, kv.data());
    c.read_window(0, get.data());

    // E4M3 有 3 位尾数，相对误差理论约 6.25%
    float max_rel = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = get[static_cast<size_t>(i)];
        const float b = kv[static_cast<size_t>(i)];
        if (std::fabs(b) > 1e-6f) {
            max_rel = std::max(max_rel, std::fabs(a - b) / std::fabs(b));
        }
    }
    check(max_rel < 0.08f, "E4M3 相对误差应 < 8%，实际 " +
                               std::to_string(max_rel));

    // 占用应为 1 字节/元素（无 scale）
    check(c.bytes() == 4LL * 32,
          "E4M3 滑窗应为 4*32=128 字节，实际 " + std::to_string(c.bytes()));

    // E4M3 -> F32 切换应保留数据
    const int64_t b0 = c.bytes();
    check(c.set_dtype(KvDtype::F32), "切到 fp32");
    check(c.bytes() > b0, "fp32 占用应更大");
    c.read_window(0, get.data());
    float max_rel2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = get[static_cast<size_t>(i)];
        const float b = kv[static_cast<size_t>(i)];
        if (std::fabs(b) > 1e-6f) {
            max_rel2 = std::max(max_rel2, std::fabs(a - b) / std::fabs(b));
        }
    }
    check(max_rel2 < 0.08f, "E4M3->F32 后数据应保留");
}

void test_e4m3_saturation() {
    // 超出 E4M3 范围（448）的值会被饱和，这是已知局限
    LayerKvCache c;
    std::string err;
    c.init(2, 32, 0, 0, KvDtype::E4M3, &err);

    std::vector<float> kv(32, 1000.0f);   // 远超 448
    std::vector<float> get(32, 0.0f);
    c.write_window(0, kv.data());
    c.read_window(0, get.data());

    bool all_448 = true;
    for (float v : get) {
        if (std::fabs(v - 448.0f) > 1e-3f) all_448 = false;
    }
    check(all_448, "超范围值应饱和到 448");

    // 正常范围内应正常
    std::vector<float> ok(32, 100.0f);
    c.write_window(1, ok.data());
    c.read_window(1, get.data());
    // E4M3 在 100 附近步长为 8（2^(6-7) * 2 * 1/8 = 0.125 的 64 倍区间），
    // 所以 100 只能表示成 96 或 104，容差必须放宽到半个步长以上。
    check(std::fabs(get[0] - 100.0f) <= 8.0f,
          "100 应正常编码解码（容差 8），实际 " + std::to_string(get[0]));
}

void test_real_sizes() {
    // 真实参数：40 层，window=128，head_dim=512
    // 4 个 kv_source 层（2/8/14/20）需要压缩缓存
    constexpr int32_t kWindow = 128;
    constexpr int32_t kHeadDim = 512;
    constexpr int64_t kSeq = 1 << 20;   // 1M

    // 单层滑窗 fp32
    LayerKvCache c;
    std::string err;
    check(c.init(kWindow, kHeadDim, 0, 0, KvDtype::F32, &err), "init");
    const int64_t per_layer = c.bytes();
    check(per_layer == 128LL * 512 * 4,
          "单层滑窗应为 262144 字节，实际 " + std::to_string(per_layer));

    const int64_t all_40 = per_layer * 40;
    std::printf("  40 层滑窗 fp32: %.2f MiB（与上下文长度无关）\n",
                static_cast<double>(all_40) / (1024.0 * 1024.0));
    check(all_40 == 10485760, "40 层滑窗应恰为 10 MiB");

    // ratio=2 的压缩层，1M 上下文
    LayerKvCache cc;
    check(cc.init(kWindow, kHeadDim, 2, kSeq / 2, KvDtype::F32, &err),
          "init compress");
    const double mb = static_cast<double>(cc.bytes()) / (1024.0 * 1024.0);
    std::printf("  ratio=2 单层压缩 fp32 @1M: %.1f MiB\n", mb);
    check(mb > 1000.0 && mb < 1100.0, "应约 1024 MiB");

    // 降到 int8 后
    cc.set_dtype(KvDtype::I8);
    const double mb8 = static_cast<double>(cc.bytes()) / (1024.0 * 1024.0);
    std::printf("  同上 int8: %.1f MiB\n", mb8);
    check(mb8 < mb * 0.30, "int8 应显著小于 fp32");
}

}  // namespace

int main() {
    std::printf("=== KV 缓存自检 ===\n\n");

    std::printf("[init]\n");           test_init();
    std::printf("[window roundtrip]\n"); test_window_roundtrip();
    std::printf("[ring wrap]\n");      test_ring_wrap();
    std::printf("[int8]\n");           test_i8_precision();
    std::printf("[int4]\n");           test_i4_precision();
    std::printf("[compress]\n");       test_compress();
    std::printf("[set dtype]\n");      test_set_dtype();
    std::printf("[e4m3]\n");           test_e4m3();
    std::printf("[e4m3 saturation]\n"); test_e4m3_saturation();
    std::printf("[real sizes]\n");     test_real_sizes();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
