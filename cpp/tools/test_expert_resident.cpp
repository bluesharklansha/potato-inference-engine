// ============================================================================
// test_expert_resident.cpp -- 常驻池 + 闲时预取自检
//
// 验证用户明确定义的三个语义：
//   1. 确定性读取永远优先（预取必须让路）
//   2. 预取窗口：确定性读完之后开始，路由结果出来时结束
//   3. 路由结果出来后按真值处理：保留对的、丢弃错的、补取缺的
// ============================================================================
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "expert_resident.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

/// 造一段可识别的数据
std::vector<uint8_t> make_src(int32_t tag, int64_t bytes) {
    std::vector<uint8_t> v(static_cast<size_t>(bytes));
    for (int64_t i = 0; i < bytes; ++i) {
        v[static_cast<size_t>(i)] = static_cast<uint8_t>((tag + i) & 0xFF);
    }
    return v;
}

ResidentConfig make_cfg(int32_t slots, int64_t slot_bytes) {
    ResidentConfig c;
    c.device = 0;
    c.slot_bytes = slot_bytes;
    c.n_slots = slots;
    c.enable_prefetch = true;
    return c;
}

bool g_gpu_ok = false;

void probe_gpu() {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) g_gpu_ok = true;
    std::printf("GPU: %s (%d 块)\n\n", g_gpu_ok ? "可用" : "不可用", n);
}

void test_init() {
    std::printf("[初始化]\n");
    if (!g_gpu_ok) { std::printf("  跳过（无 GPU）\n"); return; }

    ExpertResidentPool pool;
    std::string err;
    const bool ok = pool.init(make_cfg(8, 1 << 20), &err);
    check(ok, "init 应成功: " + err);
    if (!ok) return;
    check(pool.ready(), "应就绪");
    std::printf("%s", pool.describe().c_str());
}

void test_deterministic_hit() {
    std::printf("[确定性命中]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(8, 1 << 20), &err)) return;

    auto src = make_src(1, 4096);
    const void* p1 = pool.ensure_resident(3, 77, src.data(), 4096, &err);
    check(p1 != nullptr, "首次应搬入");

    const void* p2 = pool.ensure_resident(3, 77, src.data(), 4096, &err);
    check(p2 == p1, "第二次应命中同一块显存");
    check(pool.stats().deterministic_hits >= 1, "应记录命中");

    std::printf("  请求 %lld, 命中 %lld\n",
                (long long)pool.stats().deterministic_loads,
                (long long)pool.stats().deterministic_hits);
}

void test_peek_does_not_load() {
    std::printf("[peek 不触发加载]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(8, 1 << 20), &err)) return;

    auto src = make_src(2, 4096);
    check(pool.peek(1, 2) == nullptr, "未加载时 peek 应返回空");
    const int64_t before = pool.stats().deterministic_loads;

    pool.ensure_resident(1, 2, src.data(), 4096, &err);
    check(pool.peek(1, 2) != nullptr, "加载后 peek 应有值");
    check(pool.stats().deterministic_loads == before + 1,
          "peek 本身不应增加加载计数");
}

void test_prefetch_window() {
    // 用户定义的窗口：确定性读完 -> 开始预取 -> 路由出来 -> 结束
    std::printf("[预取窗口]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(16, 1 << 20), &err)) return;

    auto src = make_src(3, 4096);

    // 1. 确定性读取（本 token 必需）
    pool.ensure_resident(5, 10, src.data(), 4096, &err);
    pool.ensure_resident(5, 11, src.data(), 4096, &err);

    // 2. 确定性读完后，开始预取下一个 token
    pool.begin_prefetch();

    // 3. 预取 3 个（模拟预测）
    const bool a = pool.step_prefetch(6, 100, 0, src.data(), 4096, &err);
    const bool b = pool.step_prefetch(6, 101, 0, src.data(), 4096, &err);
    const bool c = pool.step_prefetch(6, 102, 0, src.data(), 4096, &err);
    check(a && b && c, "三次预取都应成功");
    check(pool.stats().prefetch_completed == 3, "应记录 3 次预取完成");

    // 4. 路由结果出来：真实是 {100, 101, 200}
    //    100/101 猜对，102 猜错，200 没预取
    std::vector<int32_t> routed{100, 101, 200};
    std::vector<int32_t> still_needed;
    pool.finish_prefetch(6, routed, &still_needed);

    std::printf("  预取 3 个，实际需要 {100,101,200}\n");
    std::printf("  命中 %lld, 浪费 %lld, 还需补取 %zu 个\n",
                (long long)pool.stats().prefetch_hits,
                (long long)pool.stats().prefetch_wasted,
                still_needed.size());

    check(pool.stats().prefetch_hits == 2, "应命中 2 个（100/101）");
    check(pool.stats().prefetch_wasted == 1, "应浪费 1 个（102）");
    check(still_needed.size() == 1 && still_needed[0] == 200,
          "应报告需补取 200");

    // 5. 猜错的 102 应已被释放
    check(pool.peek(6, 102) == nullptr, "预测错的应被释放");
    check(pool.peek(6, 100) != nullptr, "预测对的应保留");
}

void test_yield_to_deterministic() {
    // 确定性请求必须让预取让路
    std::printf("[确定性优先]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(16, 1 << 20), &err)) return;

    auto src = make_src(4, 4096);

    pool.begin_prefetch();
    check(pool.step_prefetch(7, 1, 0, src.data(), 4096, &err), "第一次预取应成功");

    // 模拟：有确定性请求来了
    pool.set_yield_flag(true);
    const bool after = pool.step_prefetch(7, 2, 0, src.data(), 4096, &err);
    std::printf("  置让路标志后再预取: %s\n", after ? "仍搬了" : "已让路");
    check(!after, "有确定性请求时预取应让路");

    // 确定性请求照常进行
    const void* p = pool.ensure_resident(7, 99, src.data(), 4096, &err);
    check(p != nullptr, "确定性请求不受影响");
}

void test_no_evict_on_prefetch() {
    // 预取不应驱逐常驻专家（那是确定性请求才做的）
    std::printf("[预取不驱逐]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    // 只给 2 个槽
    if (!pool.init(make_cfg(2, 1 << 20), &err)) return;

    auto src = make_src(5, 4096);
    pool.ensure_resident(0, 0, src.data(), 4096, &err);
    pool.ensure_resident(0, 1, src.data(), 4096, &err);

    pool.begin_prefetch();
    const bool r = pool.step_prefetch(0, 2, 0, src.data(), 4096, &err);
    std::printf("  槽位满时预取: %s\n", r ? "成功" : "跳过");
    check(!r, "槽位满时预取应跳过，不驱逐常驻专家");
    check(pool.peek(0, 0) != nullptr, "原常驻专家应还在");
    check(pool.peek(0, 1) != nullptr, "原常驻专家应还在");
}

void test_deterministic_evicts() {
    // 确定性请求可以驱逐
    std::printf("[确定性可驱逐]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(2, 1 << 20), &err)) return;

    auto src = make_src(6, 4096);
    pool.ensure_resident(0, 0, src.data(), 4096, &err);   // 最旧
    pool.ensure_resident(0, 1, src.data(), 4096, &err);

    // 第三个确定性请求 → 应驱逐最旧的
    const void* p = pool.ensure_resident(0, 2, src.data(), 4096, &err);
    check(p != nullptr, "槽满时确定性请求应能驱逐后成功");
    std::printf("  驱逐 %lld 次\n", (long long)pool.stats().evictions);
    check(pool.stats().evictions >= 1, "应记录驱逐");

    check(pool.peek(0, 0) == nullptr, "最旧的（专家0）应被驱逐");
    check(pool.peek(0, 1) != nullptr, "次旧的应保留");
    check(pool.peek(0, 2) != nullptr, "新来的应在");
}

void test_oversize() {
    std::printf("[超容量]\n");
    if (!g_gpu_ok) return;

    ExpertResidentPool pool;
    std::string err;
    if (!pool.init(make_cfg(4, 4096), &err)) return;

    auto src = make_src(7, 8192);
    const void* p = pool.ensure_resident(0, 0, src.data(), 8192, &err);
    std::printf("  专家(8192B) > 槽(4096B): %s\n", p ? "塞进去了" : "拒绝");
    check(p == nullptr, "超槽容量应拒绝，不硬塞");
}

}  // namespace

int main() {
    std::printf("=== 常驻池 / 闲时预取自检 ===\n\n");
    probe_gpu();

    test_init();
    test_deterministic_hit();
    test_peek_does_not_load();
    test_prefetch_window();
    test_yield_to_deterministic();
    test_no_evict_on_prefetch();
    test_deterministic_evicts();
    test_oversize();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
