#pragma once

// CPU lane 的持久线程池 —— 先自旋、再停泊
//
// 为什么需要：原来 cpu_expert_mt 每算一个专家就 spawn N 个线程再 join。
// 一层 2 专家 x 3 张量 = 6 次 par_matvec，每次 spawn 8 个线程 ->
// 一层 48 次线程创建，一个 token 1920 次。
//
// 为什么不是「纯停泊」的池（第一版写了，实测更慢）：
//   每个专家要 3 次 run()（gate / up / down），每次 notify_all 唤醒 7 个
//   停泊线程，其中 6 个发现没活又睡回去。一个 token 40 层 x 3 = 120 次
//   唤醒风暴，每次唤醒 ~50 us -> 单专家从 8.35 ms 掉到 14.1 ms。
//   而单个任务只有 1~2 ms，**自旋等待比唤醒便宜**。
//
// 所以：worker 先自旋 spin_ 次（约 20~60 us，用 _mm_pause 让出超线程），
// 找不到活再退回条件变量真停泊。长空闲时不会烧 CPU。
//
// 正确性要点（第一版在这里写错过）：
//   * 任务数是 n，工作线程只有 n-1 个 -> **调用方自己也必须领任务**，
//     否则最后一个任务没人做，remaining_ 永远到不了 0（死锁）。
//   * 工作线程在**持锁时**读取 job_/next_ 并取走任务，执行任务期间放锁；
//     这样调用方把 job_ 置空时（只会在 remaining_==0 之后）不可能有
//     线程还握着已销毁的 job 指针。
//   * 用 atomic 的 gen_ 做自旋检查，避免自旋时反复抢互斥量。

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__)
#include <immintrin.h>
#define DSV41_PAUSE() _mm_pause()
#else
#define DSV41_PAUSE() ((void)0)
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace dsv41 {

class CpuLanePool {
public:
    /// 按 processor group（NUMA 节点）取池。
    /// group < 0 或未启用绑核时统一用 0 号池（不绑核）。
    static CpuLanePool& instance(int32_t group = 0) {
        // 最多 4 个 group（Windows 每 64 逻辑核一个 group，本机 72 核 = 2 个）
        static CpuLanePool pools[4];
        const int32_t g = (group >= 0 && group < 4) ? group : 0;
        pools[g].group_ = g;
        return pools[g];
    }

    /// 把 [0, n) 分给池里的线程执行 job(i)，全部完成后返回。
    void run(int32_t n, const std::function<void(int32_t)>& job) {
        run(n, n, job);
    }

    /// 通用版：n_workers 个参与者（含调用方）分摊 n_tasks 个任务。
    ///
    /// 为什么要把「参与者数」和「任务数」分开：gate 和 up 是同形状的两个
    /// 张量、同一份 x，合成一次 run（n_tasks = 2*n_workers）可以少一次
    /// 「通知-等待」往返；但参与者仍然只有 n_workers 个 —— 不能靠调大 n
    /// 来实现，否则 worker 线程数会一起翻倍（多出来的只会空转）。
    void run(int32_t n_workers, int32_t n_tasks,
             const std::function<void(int32_t)>& job) {
        if (n_tasks <= 0) return;
        if (n_workers <= 1) {
            for (int32_t i = 0; i < n_tasks; ++i) job(i);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        ensure_workers(static_cast<size_t>(n_workers));  // 只建 n-1 个，自己算一个
        job_ = &job;
        n_ = n_tasks;
        next_ = 0;
        remaining_ = n_tasks;
        gen_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();

        // 调用方自己也领任务
        for (;;) {
            if (next_ >= n_) break;
            const int32_t i = next_++;
            lk.unlock();
            job(i);
            lk.lock();
            if (--remaining_ == 0) done_cv_.notify_all();
        }
        done_cv_.wait(lk, [this] { return remaining_ == 0; });
        job_ = nullptr;
    }

    /// 预先建好 worker 线程。
    ///
    /// 首次 run() 会现场创建 n-1 个 std::thread：7 个大约 1~3 ms，
    /// 而一个专家的计算本身只有 3~8 ms —— 这段开销直接压在 CPU lane
    /// 第一个专家的关键路径上（实测 [CPULANE] layer=0 比稳态高 2~6 ms）。
    /// CPU lane 线程启动时调一次即可。
    void warm(int32_t n) {
        if (n <= 1) return;
        std::lock_guard<std::mutex> lk(mu_);
        ensure_workers(static_cast<size_t>(n));
    }

    [[nodiscard]] int32_t workers() const {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<int32_t>(ths_.size());
    }

private:
    CpuLanePool() = default;
    ~CpuLanePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
            cv_.notify_all();
        }
        for (auto& t : ths_) {
            if (t.joinable()) t.join();
        }
    }
    CpuLanePool(const CpuLanePool&) = delete;
    CpuLanePool& operator=(const CpuLanePool&) = delete;

    void ensure_workers(size_t want) {
        const size_t need = want > 0 ? want - 1 : 0;
        while (ths_.size() < need) {
            const int32_t g = group_;
            ths_.emplace_back([this, g] {
                bind_current_thread(g);
                worker();
            });
        }
    }

    /// 把当前线程绑到第 g 个 processor group。
    /// 失败就保持不绑（不致命）—— 绑核在这个引擎里曾经造成过
    /// CUDA 驱动线程抢不到核的严重退化，所以只在显式启用时才用。
    static void bind_current_thread(int32_t g) {
#ifdef _WIN32
        if (g < 0 || !cpu_bind_enabled()) return;
        GROUP_AFFINITY ga{};
        ga.Group = static_cast<WORD>(g);
        ga.Mask = ~static_cast<KAFFINITY>(0);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
        (void)g;
#endif
    }

    static bool cpu_bind_enabled() {
        static const bool on = (std::getenv("DSV41_CPU_BIND") != nullptr);
        return on;
    }

    /// 自旋一段，看看有没有新活；返回 true 表示可以干活
    bool spin_wait(uint64_t seen) {
        constexpr int32_t kSpin = 40000;   // 约 20~60 us
        for (int32_t i = 0; i < kSpin; ++i) {
            if (gen_.load(std::memory_order_acquire) != seen) return true;
            if (stop_.load(std::memory_order_relaxed)) return true;
            DSV41_PAUSE();
        }
        return false;
    }

    void worker() {
        uint64_t seen = gen_.load(std::memory_order_acquire);
        for (;;) {
            // 先自旋，找不到活再真停泊
            if (!spin_wait(seen)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return gen_.load(std::memory_order_acquire) != seen ||
                           stop_.load(std::memory_order_relaxed);
                });
            }
            if (stop_.load(std::memory_order_relaxed)) return;
            std::unique_lock<std::mutex> lk(mu_);
            seen = gen_.load(std::memory_order_acquire);
            for (;;) {
                if (job_ == nullptr || next_ >= n_) break;
                const int32_t i = next_++;
                const std::function<void(int32_t)>* j = job_;
                lk.unlock();
                (*j)(i);
                lk.lock();
                if (--remaining_ == 0) done_cv_.notify_all();
            }
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    const std::function<void(int32_t)>* job_ = nullptr;
    int32_t n_ = 0;
    int32_t next_ = 0;
    int32_t remaining_ = 0;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> ths_;
    int32_t group_ = 0;
};

}  // namespace dsv41
