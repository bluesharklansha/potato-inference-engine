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

namespace dsv41 {

class CpuLanePool {
public:
    static CpuLanePool& instance() {
        static CpuLanePool pool;
        return pool;
    }

    /// 把 [0, n) 分给池里的线程执行 job(i)，全部完成后返回。
    void run(int32_t n, const std::function<void(int32_t)>& job) {
        if (n <= 0) return;
        if (n == 1) {
            job(0);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        ensure_workers(static_cast<size_t>(n));   // 只建 n-1 个，自己算一个
        job_ = &job;
        n_ = n;
        next_ = 0;
        remaining_ = n;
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
            ths_.emplace_back([this] { worker(); });
        }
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
};

}  // namespace dsv41
