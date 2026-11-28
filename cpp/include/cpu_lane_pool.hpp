#pragma once

// CPU lane 的持久线程池
//
// 为什么需要：原来 cpu_expert_mt 每算一个专家就 spawn N 个线程再 join。
// 一层 2 个专家 x 3 个张量 = 6 次 par_matvec，每次 spawn 8 个线程 ->
// 一层 48 次线程创建，一个 token 1920 次。每次 create+join 约 30~60 us，
// 光这一项就是 60~115 ms/token，而且会打断 CUDA 的提交节奏。
//
// 现在进程内只创建一次，之后每次只用条件变量唤醒，单次开销 ~2 us。
//
// 正确性要点（第一版在这里写错过）：
//   * 任务数是 n，工作线程只有 n-1 个 -> **调用方自己也必须领任务**，
//     否则最后一个任务没人做，remaining_ 永远到不了 0（死锁）。
//   * 工作线程在**持锁时**读取 job_/next_ 并取走任务，执行任务期间放锁；
//     这样调用方把 job_ 置空时（只会在 remaining_==0 之后）不可能有
//     线程还握着已销毁的 job 指针。

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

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
        ++gen_;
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
            stop_ = true;
            ++gen_;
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

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return gen_ != seen || stop_; });
            if (stop_) return;
            seen = gen_;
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
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::vector<std::thread> ths_;
};

}  // namespace dsv41
