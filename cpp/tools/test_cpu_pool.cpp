// test_cpu_pool.cpp -- 单独压 CpuLanePool，排除推理路径的干扰
#include <atomic>
#include <cstdio>
#include <vector>

#include "cpu_lane_pool.hpp"

int main() {
    auto& pool = dsv41::CpuLanePool::instance();
    std::atomic<long long> total{0};

    for (int32_t iter = 0; iter < 2000; ++iter) {
        const int32_t n = 8;
        std::vector<double> part(static_cast<size_t>(n), 0.0);
        pool.run(n, [&](int32_t i) {
            double s = 0.0;
            for (int32_t k = 0; k < 1000; ++k) s += static_cast<double>(k + i);
            part[static_cast<size_t>(i)] = s;
        });
        for (int32_t i = 0; i < n; ++i) {
            if (part[static_cast<size_t>(i)] <= 0.0) {
                std::printf("iter %d: part[%d] 没被写（任务漏了）\n", iter, i);
                return 1;
            }
        }
        total += n;
        if ((iter % 500) == 0) {
            std::printf("iter %d ok\n", iter);
            std::fflush(stdout);
        }
    }
    std::printf("全部通过，共 %lld 个任务\n", static_cast<long long>(total));
    return 0;
}
