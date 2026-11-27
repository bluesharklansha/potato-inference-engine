// ============================================================================
// test_mover.cpp -- 双缓冲搬运器自检（真实 GPU）
//
// 验证：
//   1. 初始化时分配两块显存 + pinned host
//   2. 单次搬运后显存内容与源一致
//   3. ping-pong 交换后，前一批数据仍在（在旧缓冲里）
//   4. 超容量请求被拒绝而不是崩溃
//   5. 多轮搬运 + 交换的流水线不出错
// ============================================================================
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/expert_mover.cuh"

using namespace dsv41::cuda;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

/// 从显存读回一块字节
std::vector<uint8_t> read_device(void* dev, int64_t bytes) {
    std::vector<uint8_t> out(static_cast<size_t>(bytes), 0);
    cudaMemcpy(out.data(), dev, static_cast<size_t>(bytes),
               cudaMemcpyDeviceToHost);
    return out;
}

void test_init() {
    ExpertMover m;
    std::string err;
    // 64 MiB 总预算 -> 每块 32 MiB
    const bool ok = m.init(64LL << 20, 0, &err);
    check(ok, "init: " + err);
    if (!ok) return;

    check(m.ready(), "ready 应为真");
    const int64_t cap = m.slot_capacity();
    std::printf("  每块容量 %.1f MiB\n",
                static_cast<double>(cap) / (1024.0 * 1024.0));
    check(cap == 32LL << 20, "每块应为 32 MiB，实际 " +
                                 std::to_string(cap));
    check(m.current().device_ptr != nullptr, "当前缓冲应有显存指针");
    check(m.next().device_ptr != nullptr, "下一块缓冲应有显存指针");
    check(m.current().device_ptr != m.next().device_ptr,
          "两块缓冲的显存地址应不同");
    check(m.current().host_ptr != m.next().host_ptr,
          "两块缓冲的 host 地址应不同");
    check(m.io_stream() != nullptr, "io_stream 应创建");
    check(m.compute_stream() != nullptr, "compute_stream 应创建");
    check(m.io_stream() != m.compute_stream(),
          "io 与 compute 应为不同 stream");
    std::printf("%s", m.describe().c_str());
}

void test_basic_move() {
    ExpertMover m;
    std::string err;
    if (!m.init(32LL << 20, 0, &err)) {
        check(false, "init: " + err);
        return;
    }

    // 造 1 MiB 源数据
    const int64_t N = 1LL << 20;
    std::vector<uint8_t> src(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        src[static_cast<size_t>(i)] = static_cast<uint8_t>(i & 0xFF);
    }

    MoveRequest r;
    r.src = src.data();
    r.bytes = N;
    r.dst_offset = 0;
    r.layer = 3;
    r.expert = 17;

    const int32_t n = m.submit_current(&r, 1);
    check(n == 1, "submit_current 应接受 1 个请求");
    check(m.sync_io(&err), "sync_io: " + err);

    auto got = read_device(m.current().device_ptr, N);
    check(got.size() == static_cast<size_t>(N), "读回长度不符");

    int diff = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (got[static_cast<size_t>(i)] != src[static_cast<size_t>(i)]) ++diff;
    }
    check(diff == 0, "显存内容应与源一致，失配 " + std::to_string(diff) + " 字节");

    std::printf("%s", m.describe().c_str());
}

void test_offset() {
    ExpertMover m;
    std::string err;
    if (!m.init(32LL << 20, 0, &err)) return;

    const int64_t N = 4096;
    std::vector<uint8_t> src(static_cast<size_t>(N), 0xAB);
    MoveRequest r;
    r.src = src.data();
    r.bytes = N;
    r.dst_offset = 1 << 20;   // 写到 1 MiB 处

    check(m.submit_current(&r, 1) == 1, "submit 应接受");
    check(m.sync_io(&err), "sync_io");

    // 读 1 MiB 处的 4 KiB
    std::vector<uint8_t> got(static_cast<size_t>(N), 0);
    cudaMemcpy(got.data(),
               static_cast<uint8_t*>(m.current().device_ptr) + (1 << 20),
               static_cast<size_t>(N), cudaMemcpyDeviceToHost);
    bool all_ab = true;
    for (uint8_t v : got) if (v != 0xAB) all_ab = false;
    check(all_ab, "dst_offset 处的数据应为 0xAB");

    // 偏移 0 处应该是 0（初始化 memset）
    std::vector<uint8_t> zero(static_cast<size_t>(N), 1);
    cudaMemcpy(zero.data(), m.current().device_ptr, static_cast<size_t>(N),
               cudaMemcpyDeviceToHost);
    bool all_zero = true;
    for (uint8_t v : zero) if (v != 0) all_zero = false;
    check(all_zero, "未写入区域应为 0");
}

void test_pingpong() {
    ExpertMover m;
    std::string err;
    if (!m.init(32LL << 20, 0, &err)) return;

    const int64_t N = 1LL << 16;   // 64 KiB
    std::vector<uint8_t> a(static_cast<size_t>(N), 0x11);
    std::vector<uint8_t> b(static_cast<size_t>(N), 0x22);

    void* buf0 = m.current().device_ptr;
    void* buf1 = m.next().device_ptr;

    // 第 1 步：当前缓冲写 0x11
    MoveRequest r0;
    r0.src = a.data();
    r0.bytes = N;
    r0.dst_offset = 0;
    check(m.submit_current(&r0, 1) == 1, "submit_current #1");
    check(m.sync_io(&err), "sync_io #1");

    // 第 2 步：下一块缓冲写 0x22（预取）
    MoveRequest r1;
    r1.src = b.data();
    r1.bytes = N;
    r1.dst_offset = 0;
    check(m.submit(&r1, 1) == 1, "submit(next) #1");

    // 第 3 步：交换
    check(m.swap_after_compute(&err), "swap #1: " + err);
    check(m.current().device_ptr == buf1, "交换后当前缓冲应是原 buf1");
    check(m.next().device_ptr == buf0, "交换后下一块应是原 buf0");

    // 当前缓冲应是 0x22
    {
        auto got = read_device(m.current().device_ptr, N);
        bool all_22 = true;
        for (uint8_t v : got) if (v != 0x22) all_22 = false;
        check(all_22, "交换后当前缓冲应为 0x22");
    }

    // 旧缓冲（现为 next）应仍是 0x11
    {
        auto got = read_device(m.next().device_ptr, N);
        bool all_11 = true;
        for (uint8_t v : got) if (v != 0x11) all_11 = false;
        check(all_11, "交换后旧缓冲应保留 0x11");
    }

    std::printf("%s", m.describe().c_str());
    check(m.stats().buffers_swapped == 1, "应交换 1 次");
}

void test_overflow() {
    ExpertMover m;
    std::string err;
    if (!m.init(8LL << 20, 0, &err)) return;   // 每块 4 MiB

    const int64_t cap = m.slot_capacity();
    std::vector<uint8_t> small(1024, 0x55);

    // 正常请求
    MoveRequest ok_req;
    ok_req.src = small.data();
    ok_req.bytes = 1024;
    ok_req.dst_offset = 0;
    check(m.submit_current(&ok_req, 1) == 1, "正常请求应接受");

    // 超出容量的请求
    MoveRequest big;
    big.src = small.data();
    big.bytes = cap + 4096;
    big.dst_offset = 0;
    const int32_t accepted = m.submit_current(&big, 1);
    check(accepted == 0, "超容量请求应被拒绝，实际接受 " +
                             std::to_string(accepted));
    check(m.stats().rejected_overflow > 0, "应记录溢出拒绝");

    // 偏移超界的请求
    MoveRequest off;
    off.src = small.data();
    off.bytes = 1024;
    off.dst_offset = cap - 512;   // 尾部越界
    check(m.submit_current(&off, 1) == 0, "尾部越界请求应被拒绝");

    std::printf("%s", m.describe().c_str());
}

void test_pipeline() {
    ExpertMover m;
    std::string err;
    if (!m.init(32LL << 20, 0, &err)) return;

    const int64_t N = 1LL << 15;   // 32 KiB

    // 模拟 8 个 token 的流水线
    int errors = 0;
    for (int step = 0; step < 8; ++step) {
        std::vector<uint8_t> data(static_cast<size_t>(N),
                                  static_cast<uint8_t>(step * 17 + 1));
        MoveRequest r;
        r.src = data.data();
        r.bytes = N;
        r.dst_offset = 0;

        // 本步用当前缓冲
        if (m.submit_current(&r, 1) != 1) ++errors;
        if (!m.sync_io(&err)) ++errors;

        // 校验当前缓冲
        auto got = read_device(m.current().device_ptr, N);
        bool match = true;
        for (uint8_t v : got) {
            if (v != static_cast<uint8_t>(step * 17 + 1)) match = false;
        }
        if (!match) ++errors;

        // 预取下一步到 next，然后交换
        std::vector<uint8_t> nxt(static_cast<size_t>(N),
                                 static_cast<uint8_t>((step + 1) * 17 + 1));
        MoveRequest rn;
        rn.src = nxt.data();
        rn.bytes = N;
        rn.dst_offset = 0;
        if (m.submit(&rn, 1) != 1) ++errors;
        if (!m.swap_after_compute(&err)) ++errors;
    }
    check(errors == 0, "8 步流水线应无错误，实际 " + std::to_string(errors));

    std::printf("%s", m.describe().c_str());
}

void test_empty() {
    ExpertMover m;
    std::string err;
    // 未初始化时各接口应安全失败
    check(!m.ready(), "未初始化时 ready 应为假");
    MoveRequest r;
    check(m.submit(&r, 1) == 0, "未初始化 submit 应返回 0");
    check(!m.sync_io(&err), "未初始化 sync_io 应失败");

    // 非法参数
    check(!m.init(0, 0, &err), "total_bytes=0 应失败");
    check(!m.init(100, 0, &err), "过小容量应失败");
}

}  // namespace

int main() {
    std::printf("=== 双缓冲搬运器自检 ===\n\n");

    int devs = 0;
    cudaGetDeviceCount(&devs);
    std::printf("可见设备 %d\n\n", devs);
    if (devs == 0) {
        std::printf("无 CUDA 设备，跳过\n");
        return 0;
    }
    cudaSetDevice(0);

    std::printf("[init]\n");        test_init();
    std::printf("[basic move]\n");  test_basic_move();
    std::printf("[offset]\n");      test_offset();
    std::printf("[ping-pong]\n");   test_pingpong();
    std::printf("[overflow]\n");    test_overflow();
    std::printf("[pipeline]\n");    test_pipeline();
    std::printf("[empty]\n");       test_empty();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
