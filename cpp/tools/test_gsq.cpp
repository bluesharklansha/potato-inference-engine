// ============================================================================
// test_gsq.cpp -- GSQ-RCO 兼容性分析自检
//
// 用法：dsv41_gsq_test <gsq-rco 文件的某个分片>
//
// 这个测试不验证「能不能跑」，而是验证「能不能正确报告不能跑的部分」。
// GSQ-RCO 里的类型 42 块长已知但位布局未知，本实现明确报错而不猜测。
// ============================================================================
#include <cstdio>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "gsq_rco.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

void test_decodable_set() {
    // 本项目已实现的类型
    for (int32_t t : {0, 8, 13, 14, 16, 17, 19, 20, 30}) {
        check(gsq_type_decodable(t),
              "type " + std::to_string(t) + " 应可解码");
    }
    // GSQ-RCO 用到的，现在都已实现
    for (int32_t t : {21, 22, 23, 29, 42}) {
        check(gsq_type_decodable(t),
              "type " + std::to_string(t) + " 应可解码");
    }
    // 未知类型
    check(!gsq_type_decodable(999), "未知类型应报不可解码");
}

void test_real_file(const char* path) {
    GgufLoader loader;
    std::string err;
    if (!loader.open({path}, &err)) {
        std::printf("  打不开 %s: %s\n", path, err.c_str());
        check(false, "应能打开 GSQ-RCO 分片");
        return;
    }

    const GsqReport r = analyze_gsq(loader);
    std::printf("%s", describe_gsq(r).c_str());

    check(r.is_gsq_rco, "应识别为 GSQ-RCO");
    check(!r.type_counts.empty(), "应有类型统计");

    // 类型 42（Q2_0）已实现，不再阻塞
    check(!r.has_type42, "类型 42 已实现，不应再标记为阻塞");
    // 但应有可解码的部分
    check(r.usable(), "应有可解码的部分");
    check(r.bytes_decodable > 0, "可解码字节应 > 0");

    std::printf("  可解码 %.2f MiB, 缺失 %.2f MiB\n",
                static_cast<double>(r.bytes_decodable) / (1024.0 * 1024.0),
                static_cast<double>(r.bytes_missing) / (1024.0 * 1024.0));

    // 全部类型都应可解码
    check(r.fully_supported(), "所有类型都已实现，应报告完整支持");
}

void test_naive_is_not_gsq(const char* path) {
    GgufLoader loader;
    std::string err;
    if (!loader.open({path}, &err)) {
        check(false, "应能打开对照文件");
        return;
    }
    const GsqReport r = analyze_gsq(loader);
    std::printf("\n对照文件（非 GSQ）:\n%s", describe_gsq(r).c_str());
    check(!r.is_gsq_rco, "普通文件不应被识别为 GSQ-RCO");
    check(!r.has_type42, "普通文件不应有类型 42");
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== GSQ-RCO 兼容性分析自检 ===\n\n");

    std::printf("[decodable set]\n");
    test_decodable_set();

    if (argc >= 2) {
        std::printf("\n[real GSQ-RCO file]\n");
        test_real_file(argv[1]);
    }
    if (argc >= 3) {
        std::printf("\n[non-GSQ control]\n");
        test_naive_is_not_gsq(argv[2]);
    }

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
