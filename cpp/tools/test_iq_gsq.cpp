// ============================================================================
// test_iq_gsq.cpp -- 用真实 GSQ-RCO 文件验证 IQ3_S / IQ2_S / IQ4_XS
//
// 验证方式：从真实文件取张量，反量化后检查
//   1. 不崩溃、不越界
//   2. 数值全部有限
//   3. 量级合理（不是全零、不是天文数字）
//
// 没有 ggml 的参考输出可比，所以不能验「逐位一致」。
// 但能验「结构读对了」——如果块结构错了，解出来的值会明显异常
// （全零 / 全同 / 数量级爆炸）。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "gguf_loader.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

struct Stats {
    double rms = 0;
    float mn = 1e30f, mx = -1e30f;
    int64_t nonfinite = 0;
    int64_t zeros = 0;
    int64_t n = 0;
};

Stats analyze(const std::vector<float>& v) {
    Stats s;
    double acc = 0;
    s.n = static_cast<int64_t>(v.size());
    for (float x : v) {
        if (!std::isfinite(x)) { ++s.nonfinite; continue; }
        if (x == 0.0f) ++s.zeros;
        if (x < s.mn) s.mn = x;
        if (x > s.mx) s.mx = x;
        acc += static_cast<double>(x) * x;
    }
    s.rms = std::sqrt(acc / static_cast<double>(std::max<int64_t>(1, s.n)));
    return s;
}

void test_type(GgufLoader& loader, int32_t tid, const char* tname) {
    std::printf("[%s]\n", tname);

    // 找第一个该类型的张量
    const TensorRef* target = nullptr;
    for (const TensorRef& t : loader.all_tensors()) {
        if (static_cast<int32_t>(t.type) == tid) { target = &t; break; }
    }
    if (target == nullptr) {
        std::printf("  跳过：文件里没有该类型\n");
        return;
    }
    std::printf("  %s  shape=", target->name.c_str());
    for (int64_t d : target->shape) std::printf("%lld ", (long long)d);
    std::printf("\n");

    // 只解前 2 行，够验证结构
    const int32_t row_elems = static_cast<int32_t>(target->shape[0]);
    if (row_elems <= 0 || !dequant_compatible(tid, row_elems)) {
        std::printf("  跳过：行内元素 %d 不是块大小的整数倍\n", row_elems);
        return;
    }

    std::vector<float> out(static_cast<size_t>(row_elems), 0.0f);
    const uint8_t* base = loader.data(*target);
    check(base != nullptr, "应能取到数据指针");
    if (!base) return;

    const int64_t row_bytes = target->n_bytes / target->shape[1];
    std::printf("  每行 %d 元素 / %lld 字节 (%.4f B/elem)\n", row_elems,
                (long long)row_bytes,
                static_cast<double>(row_bytes) / row_elems);

    for (int32_t r = 0; r < 2; ++r) {
        const bool ok = dequant_by_type(
            tid, base + static_cast<int64_t>(r) * row_bytes, out.data(),
            row_elems);
        check(ok, std::string(tname) + " 第 " + std::to_string(r) +
                      " 行反量化应成功");
        if (!ok) continue;

        const Stats s = analyze(out);
        std::printf("    行%d: rms=%.6f min=%.4f max=%.4f 零=%lld 非有限=%lld\n",
                    r, s.rms, s.mn, s.mx, (long long)s.zeros,
                    (long long)s.nonfinite);

        check(s.nonfinite == 0, "不应有非有限值");
        check(s.rms > 1e-8, "不应全为零");
        check(s.rms < 1e4, "量级不应爆炸");
        // 不应全同（那说明解码器只读了同一个位置）
        check(s.mn < s.mx, "不应所有值都相同");
    }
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
    std::printf("分片 %d 张量 %d\n\n", loader.stats().n_shards,
                loader.stats().n_tensors);

    test_type(loader, 23, "IQ4_XS");
    test_type(loader, 22, "IQ2_S");
    test_type(loader, 21, "IQ3_S");
    test_type(loader, 42, "Q2_0");

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
