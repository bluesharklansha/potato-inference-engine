// ============================================================================
// expert_resident.cpp
// ============================================================================
#include "gpu_weights.hpp"
#include "expert_resident.hpp"

#include <cstdio>

#include <unordered_set>
#include "expert_heat.hpp"

#include <algorithm>
#include <sstream>
#include <cstring>

#include <cuda_runtime.h>

namespace dsv41 {

ExpertResidentPool::~ExpertResidentPool() { shutdown(); }

void ExpertResidentPool::shutdown() {
    // 整块释放：所有槽的 device_ptr 都指向 pool_base_ptr_ 的偏移，
    // 不能逐个 cudaFree（那样会 double free）。
    if (pool_base_ptr_ != nullptr) {
        cudaSetDevice(cfg_.device);
        cudaFree(pool_base_ptr_);
        pool_base_ptr_ = nullptr;
        pool_total_bytes_ = 0;
    }
    // pinned 暂存环
    for (int32_t i = 0; i < kStageN; ++i) {
        if (stage_ev_[i] != nullptr) {
            (void)cudaEventDestroy(static_cast<cudaEvent_t>(stage_ev_[i]));
            stage_ev_[i] = nullptr;
        }
        if (stage_buf_[i] != nullptr) {
            (void)cudaFreeHost(stage_buf_[i]);
            stage_buf_[i] = nullptr;
        }
    }
    stage_next_ = 0;
    stage_failed_ = false;
    for (auto& s : slots_) {
        s.device_ptr = nullptr;
    }
    slots_.clear();
    index_.clear();
    lru_.clear();
    prefetched_.clear();
}

bool ExpertResidentPool::init(const ResidentConfig& cfg, std::string* error) {
    shutdown();
    if (cfg.slot_bytes <= 0 || cfg.n_slots <= 0) {
        if (error) *error = "ResidentPool: slot_bytes / n_slots 非法";
        return false;
    }
    if (cudaSetDevice(cfg.device) != cudaSuccess) {
        if (error) *error = "ResidentPool: cudaSetDevice 失败";
        return false;
    }

    cfg_ = cfg;
    slots_.resize(static_cast<size_t>(cfg.n_slots));

    // 一次大分配，之后自己按 slot_bytes 切片。
    //
    // 原来逐槽 cudaMalloc(4 MiB) 496 次，把显存切成 496 个碎片。
    // 之后 ExpertStream 要 2.4 MiB 反而分配不出来：
    // 显存明明还剩 3 GiB，cudaMalloc 却失败，
    // 于是 forward_gpu 静默返回 false，全部专家回退 CPU，
    // 耗时从 1.6 秒变成 43 秒，而且不报任何错。
    // 按实际剩余显存收缩容量，而不是盲信 n_slots。
    //
    // 实测：8 GiB 卡上配 2 GiB 池，权重占 5.2 GiB，
    // 池把剩下的吃干净，ExpertStream 连 2 MiB 都分配不出来，
    // 于是 forward_gpu 静默返回 false，全部专家回退 CPU，
    // 耗时从 1.6 秒变成 46 秒，且不报任何错。
    //
    // 配置的 n_slots 当上限用，实际取「能装下的」。
    int64_t slots_wanted = cfg.n_slots;
    {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            // 给 ExpertStream 和 kernel 临时留出的余量
            // 余量取 512 MiB。
            //
            // 这个函数在权重上传之前调用，此刻显存还很空，
            // cudaMemGetInfo 看到的是「几乎全空」，
            // 所以直接按剩余算会把池开满，之后权重再来抢就没了。
            //
            // 实测：2 GiB 池 + 5.2 GiB 权重 = 7.2 GiB，
            // ExpertStream 的 2 MiB 分配不出来 -> 全部专家回退 CPU。
            // 512 MiB 足以覆盖 ExpertStream(8 MiB) + kernel 临时(32 MiB)
            // + 权重上传期的对齐开销。
            constexpr int64_t kReserve = 512LL << 20;
            const int64_t usable =
                static_cast<int64_t>(fr) - kReserve;
            const int64_t fit =
                usable > 0 ? usable / cfg.slot_bytes : 0;
            if (fit < slots_wanted) slots_wanted = fit;
        }
    }
    if (slots_wanted <= 0) {
        if (error) {
            *error = "ResidentPool: 剩余显存不足，一个槽都放不下";
        }
        slots_.clear();
        return false;
    }
    if (slots_wanted != cfg.n_slots) {
        cfg_.n_slots = static_cast<int32_t>(slots_wanted);
        slots_.resize(static_cast<size_t>(slots_wanted));
    }

    const int64_t total = slots_wanted * cfg.slot_bytes;
    if (cudaMalloc(&pool_base_ptr_, static_cast<size_t>(total)) != cudaSuccess) {
        if (error) {
            *error = "ResidentPool: 分配 " + std::to_string(cfg.n_slots) +
                     " x " + std::to_string(cfg.slot_bytes >> 20) +
                     " MiB 失败（总计 " + std::to_string(total >> 20) + " MiB）";
        }
        pool_base_ptr_ = nullptr;
        slots_.clear();
        return false;
    }
    pool_total_bytes_ = total;
    {
        static int dbg = 0;
        if (dbg < 4) {
            size_t fr2 = 0, t2 = 0;
            cudaMemGetInfo(&fr2, &t2);
            std::fprintf(stderr,
                         "[POOLALLOC] dev=%d total=%lld MiB, after free=%lld MiB\n",
                         cfg.device, (long long)(total >> 20),
                         (long long)(fr2 >> 20));
            ++dbg;
        }
    }

    for (int32_t i = 0; i < static_cast<int32_t>(slots_wanted); ++i) {
        void* p = static_cast<uint8_t*>(pool_base_ptr_) +
                  static_cast<int64_t>(i) * cfg.slot_bytes;
        slots_[static_cast<size_t>(i)].device_ptr = p;
        slots_[static_cast<size_t>(i)].device = cfg.device;
        slots_[static_cast<size_t>(i)].bytes = cfg.slot_bytes;
        slots_[static_cast<size_t>(i)].state = SlotState::Empty;

        // 三区标记
        const int32_t h = cfg.hot_slots();
        if (i < h) {
            slots_[static_cast<size_t>(i)].zone = 0;                 // 热
        } else if (i < h + cfg.compute_slots) {
            slots_[static_cast<size_t>(i)].zone = 1;                 // 计算
        } else {
            slots_[static_cast<size_t>(i)].zone = 2;                 // 预取
        }
    }

    stats_ = ResidentStats{};
    tick_ = 0;
    yield_requested_ = false;
    prefetching_ = false;
    return true;
}

int32_t ExpertResidentPool::find_free_slot() {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].state == SlotState::Empty) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ExpertResidentPool::find_free_slot_in_zone(int32_t zone) {
    if (!cfg_.partitioned()) return find_free_slot();
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].zone != zone) continue;
        if (slots_[i].state == SlotState::Empty) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ExpertResidentPool::find_victim_in_zone(int32_t zone) {
    // 热区（zone 0）不可驱逐 —— 这是分区模式的核心保证
    if (zone == 0 && cfg_.partitioned()) return -1;

    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        const int32_t idx = *it;
        if (idx < 0 || idx >= static_cast<int32_t>(slots_.size())) continue;
        const auto& s = slots_[static_cast<size_t>(idx)];
        if (s.zone != zone) continue;
        if (s.state == SlotState::Loading) continue;
        lru_.erase(it);
        return idx;
    }
    return -1;
}

int32_t ExpertResidentPool::release_compute_zone() {
    if (!cfg_.partitioned()) return 0;
    const int32_t h = cfg_.hot_slots();
    int32_t n = 0;
    for (int32_t i = h; i < h + cfg_.compute_slots; ++i) {
        auto& s = slots_[static_cast<size_t>(i)];
        if (s.state == SlotState::Empty) continue;
        release_slot(i);
        ++n;
    }
    return n;
}

std::string ExpertResidentPool::describe_zones() const {
    std::ostringstream os;
    if (!ready()) {
        os << "常驻池未初始化\n";
        return os.str();
    }
    if (!cfg_.partitioned()) {
        os << "常驻池（未分区）: " << cfg_.n_slots << " 槽\n";
        return os.str();
    }
    const int32_t h = cfg_.hot_slots();
    auto count = [&](int32_t lo, int32_t hi) {
        int32_t n = 0;
        for (int32_t i = lo; i < hi; ++i) {
            if (slots_[static_cast<size_t>(i)].state == SlotState::Resident) ++n;
        }
        return n;
    };
    os << "常驻池三区: 热 " << count(0, h) << "/" << h << ", 计算 "
       << count(h, h + cfg_.compute_slots) << "/" << cfg_.compute_slots
       << ", 预取 "
       << count(h + cfg_.compute_slots, cfg_.n_slots) << "/"
       << cfg_.prefetch_slots << "\n";
    return os.str();
}


int32_t ExpertResidentPool::find_victim() {
    // 优先淘汰「预取错了」的：它们的 key 不在 prefetched_ 的命中之列，
    // 但更简单的判据是 last_used 最旧。
    //
    // 这里按 LRU 选，且跳过正在 Loading 的槽（不能抢）。
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        const int32_t idx = *it;
        if (idx < 0 || idx >= static_cast<int32_t>(slots_.size())) continue;
        if (slots_[static_cast<size_t>(idx)].state == SlotState::Loading) {
            continue;
        }
        lru_.erase(it);
        return idx;
    }
    return -1;
}

void ExpertResidentPool::mark_used(int32_t slot) {
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) return;
    slots_[static_cast<size_t>(slot)].last_used = ++tick_;
    lru_.remove(slot);
    lru_.push_back(slot);
}

void ExpertResidentPool::release_slot(int32_t slot) {
    // 预取中的槽复用前必须等它的拷贝完成，否则新数据会被在飞的拷贝覆写
    {
        auto& _s = slots_[static_cast<size_t>(slot)];
        if (_s.state == SlotState::Prefetching && _s.ev != nullptr) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(_s.ev));
        }
    }
    if (slot < 0 || slot >= static_cast<int32_t>(slots_.size())) return;
    auto& s = slots_[static_cast<size_t>(slot)];
    if (s.layer >= 0 && s.expert >= 0) {
        index_.erase(Key{s.layer, s.expert, s.tag});
    }
    s.state = SlotState::Empty;
    s.layer = -1;
    s.expert = -1;
    lru_.remove(slot);
}

std::vector<std::pair<int32_t, int32_t>> ExpertResidentPool::resident_list()
    const {
    std::vector<std::pair<int32_t, int32_t>> out;
    // index_ 的 key 是 (layer, expert, tag)，同一专家有 3 个 tag。
    // 用 seen 去重，只返回 (layer, expert)。
    std::unordered_set<int64_t> seen;
    out.reserve(index_.size() / 3 + 1);
    for (const auto& kv : index_) {
        const int64_t code = (static_cast<int64_t>(kv.first.layer) << 32) |
                             static_cast<int64_t>(kv.first.expert);
        if (seen.insert(code).second) {
            out.emplace_back(kv.first.layer, kv.first.expert);
        }
    }
    return out;
}

void ExpertResidentPool::evict(int32_t layer, int32_t expert) {
    for (int32_t tag = 0; tag < 3; ++tag) {
        auto it = index_.find(Key{layer, expert, tag});
        if (it == index_.end()) continue;
        const int32_t slot = it->second;
        if (slot >= 0 && slot < static_cast<int32_t>(slots_.size())) {
            release_slot(slot);
        }
        index_.erase(it);
    }
}

const void* ExpertResidentPool::peek(int32_t layer, int32_t expert,
                                     int32_t tag) const {
    auto it = index_.find(Key{layer, expert, tag});
    if (it == index_.end()) return nullptr;
    const auto& s = slots_[static_cast<size_t>(it->second)];
    if (s.state != SlotState::Resident) return nullptr;
    return s.device_ptr;
}

const void* ExpertResidentPool::load_into_zone(int32_t zone, int32_t layer,
                                               int32_t expert, int32_t tag,
                                               const void* src, int64_t bytes,
                                               std::string* error) {
    if (!ready()) {
        if (error) *error = "ResidentPool 未初始化";
        return nullptr;
    }
    if (bytes <= 0 || bytes > cfg_.slot_bytes) {
        if (error) *error = "ResidentPool: 专家字节超槽容量";
        return nullptr;
    }
    auto it = index_.find(Key{layer, expert, tag});
    if (it != index_.end()) {
        auto& s = slots_[static_cast<size_t>(it->second)];
        if (s.state == SlotState::Resident) {
            mark_used(it->second);
            return s.device_ptr;
        }
    }

    const int32_t slot = find_free_slot_in_zone(zone);
    if (slot < 0) {
        if (error) *error = "ResidentPool: zone " + std::to_string(zone) +
                            " 无空闲槽";
        return nullptr;
    }

    auto& s = slots_[static_cast<size_t>(slot)];
    s.state = SlotState::Loading;
    if (cudaSetDevice(cfg_.device) != cudaSuccess) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: cudaSetDevice 失败";
        return nullptr;
    }
    // 用**调用方同一条流**做异步 H2D。
    //
    // 原来是阻塞 cudaMemcpy：每次池 miss 都把整条 GPU 流水线堵住。
    // 实测命中率 73.8% 但整体反而比「无池」慢 106 ms（983 -> 1089 ms），
    // 原因就是 26% 的 miss x 240 专家 = 63 次阻塞拷贝/token。
    //
    // ExpertStream::forward_batch 用的也是 matvec_stream()，所以同流即有序，
    // 不需要额外事件；层末统一 cudaStreamSynchronize 保证完成。
    if (cudaMemcpyAsync(s.device_ptr, src, static_cast<size_t>(bytes),
                        cudaMemcpyHostToDevice, matvec_stream()) != cudaSuccess) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: H2D 失败";
        return nullptr;
    }
    s.layer = layer;
    s.expert = expert;
    s.tag = tag;
    s.zone = zone;
    s.state = SlotState::Resident;
    index_[Key{layer, expert, tag}] = slot;
    mark_used(slot);
    stats_.bytes_loaded += bytes;
    return s.device_ptr;
}


const void* ExpertResidentPool::ensure_resident(int32_t layer,
                                                int32_t expert, int32_t tag,
                                                const void* src, int64_t bytes,
                                                std::string* error,
                                                void* ld_stream) {
    if (!ready()) {
        if (error) *error = "ResidentPool 未初始化";
        return nullptr;
    }
    if (bytes <= 0 || bytes > cfg_.slot_bytes) {
        if (error) *error = "ResidentPool: 专家字节超槽容量";
        return nullptr;
    }

    // 消费流（命中路径等预取事件时要用，必须提前算出来）
    const cudaStream_t _cstream =
        (ld_stream != nullptr)
            ? static_cast<cudaStream_t>(ld_stream)
            : ((load_stream_ != nullptr) ? static_cast<cudaStream_t>(load_stream_)
                                         : matvec_stream());

    std::lock_guard<std::mutex> _lk(mu_);

    // ---- 命中 ----
    auto it = index_.find(Key{layer, expert, tag});
    if (it != index_.end()) {
        auto& s = slots_[static_cast<size_t>(it->second)];
        // 投机预取正在搬：预取流和消费流不同，没有隐式顺序，
        // 必须让消费流等它的事件。
        if (s.state == SlotState::Prefetching && s.ev != nullptr) {
            if (cudaStreamWaitEvent(_cstream, static_cast<cudaEvent_t>(s.ev), 0) ==
                cudaSuccess) {
                s.state = SlotState::Resident;
                ++stats_.deterministic_hits;
                mark_used(it->second);
                return s.device_ptr;
            }
            // 等不了就当作没命中，走正常装载
        }
        if (s.state == SlotState::Resident) {
            ++stats_.deterministic_hits;
            mark_used(it->second);
            return s.device_ptr;
        }
    }

    // ---- 确定性请求优先：让预取让路 ----
    //
    // 预取正在进行时，置位让路标志并等它退出当前这一次搬运。
    // 预取每次只搬一个专家（~2 ms），所以最长等待是有界的。
    if (prefetching_) {
        yield_requested_ = true;
        ++stats_.prefetch_aborted;
        // 单线程模型下不会有真正的并发；这里只是标记，
        // step_prefetch 下一次调用就会看到并返回 false。
        prefetching_ = false;
    }

    ++stats_.deterministic_loads;

    // ---- 找槽 ----
    //
    // 分区模式（三区方案）：
    //   确定性请求进**计算区**（zone 1），用完由 release_compute_zone 释放。
    //   计算区满了可以驱逐计算区自己的 LRU，但**绝不碰热区**。
    //   计算区也满时，借预取区（zone 2）的槽 —— 预取是投机，让路给确定性。
    int32_t slot = -1;
    if (cfg_.partitioned()) {
        slot = find_free_slot_in_zone(1);
        if (slot < 0) {
            slot = find_victim_in_zone(1);
            if (slot >= 0) {
                release_slot(slot);
                ++stats_.evictions;
            }
        }
        if (slot < 0) {
            slot = find_free_slot_in_zone(2);
        }
        if (slot < 0) {
            slot = find_victim_in_zone(2);
            if (slot >= 0) {
                release_slot(slot);
                ++stats_.evictions;
            }
        }
    } else {
        slot = find_free_slot();
        if (slot < 0) {
            slot = find_victim();
            if (slot >= 0) {
                release_slot(slot);
                ++stats_.evictions;
            }
        }
    }
    if (slot < 0) {
        if (error) *error = "ResidentPool: 无可用槽位";
        return nullptr;
    }

    auto& s = slots_[static_cast<size_t>(slot)];
    s.state = SlotState::Loading;

    if (cudaSetDevice(cfg_.device) != cudaSuccess) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: cudaSetDevice 失败";
        return nullptr;
    }

    // 同步搬入：确定性请求不需要异步，它本来就该阻塞。
    //
    // 用 cudaMemcpyAsync + 等流，比 cudaMemcpy 少一次全设备同步。
    // 用**调用方同一条流**做异步 H2D。
    //
    // 原来是阻塞 cudaMemcpy：每次池 miss 都把整条 GPU 流水线堵住。
    // 实测命中率 73.8% 但整体反而比「无池」慢 106 ms（983 -> 1089 ms），
    // 原因就是 26% 的 miss x 240 专家 = 63 次阻塞拷贝/token。
    //
    // ExpertStream::forward_batch 用的也是 matvec_stream()，所以同流即有序，
    // 不需要额外事件；层末统一 cudaStreamSynchronize 保证完成。
    // 用哪条流：per-call 优先（forward_batch 传自己的拷贝流，好让 miss 的
    // H2D 和计算重叠），其次成员，最后 matvec_stream()。
    //
    // **必须 per-call**：同一个池还被共享专家（gpu_swiglu_ffn）用着，
    // 那条路要求权重与自己同流。给池设全局拷贝流会让共享专家读到没传完的
    // 缓冲 -> 非法访问 -> 整 token 1.1s -> 12.3s（实测，commit c1ed288）。
    const cudaStream_t _ld =
        (ld_stream != nullptr)
            ? static_cast<cudaStream_t>(ld_stream)
            : ((load_stream_ != nullptr)
                   ? static_cast<cudaStream_t>(load_stream_)
                   : matvec_stream());
    // ---- pinned 暂存环：pageable 源的 cudaMemcpyAsync 是同步的（~1.2 GB/s）----
    //
    // 先 host memcpy 到 pinned，再异步 H2D + event 记录。
    // 4 槽轮转：复用前先等那条 event（上一次从该槽发出的 DMA 完成）。
    bool h2d_ok = false;
    if (std::getenv("DSV41_NO_PIN_STAGE") != nullptr) stage_failed_ = true;
    if (!stage_failed_) {
        if (stage_buf_[0] == nullptr) {
            for (int32_t i = 0; i < kStageN; ++i) {
                if (cudaHostAlloc(&stage_buf_[i],
                                  static_cast<size_t>(cfg_.slot_bytes),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    stage_failed_ = true;
                    break;
                }
                cudaEvent_t ev = nullptr;
                if (cudaEventCreate(&ev) != cudaSuccess) {
                    stage_failed_ = true;
                    break;
                }
                stage_ev_[i] = static_cast<void*>(ev);
            }
            if (stage_failed_) {
                for (int32_t i = 0; i < kStageN; ++i) {
                    if (stage_ev_[i] != nullptr) {
                        (void)cudaEventDestroy(
                            static_cast<cudaEvent_t>(stage_ev_[i]));
                        stage_ev_[i] = nullptr;
                    }
                    if (stage_buf_[i] != nullptr) {
                        (void)cudaFreeHost(stage_buf_[i]);
                        stage_buf_[i] = nullptr;
                    }
                }
            }
        }
        if (!stage_failed_) {
            const int32_t si = stage_next_++ % kStageN;
            if (stage_ev_[si] != nullptr) {
                (void)cudaEventSynchronize(
                    static_cast<cudaEvent_t>(stage_ev_[si]));
            }
            std::memcpy(stage_buf_[si], src, static_cast<size_t>(bytes));
            if (cudaMemcpyAsync(s.device_ptr, stage_buf_[si],
                                static_cast<size_t>(bytes),
                                cudaMemcpyHostToDevice, _ld) == cudaSuccess &&
                cudaEventRecord(static_cast<cudaEvent_t>(stage_ev_[si]), _ld) ==
                    cudaSuccess) {
                h2d_ok = true;
            }
        }
    }
    if (!h2d_ok) {
        h2d_ok = cudaMemcpyAsync(s.device_ptr, src, static_cast<size_t>(bytes),
                                 cudaMemcpyHostToDevice, _ld) == cudaSuccess;
    }
    if (!h2d_ok) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: H2D 失败";
        return nullptr;
    }

    s.layer = layer;
    s.expert = expert;
    s.tag = tag;
    s.state = SlotState::Resident;
    index_[Key{layer, expert, tag}] = slot;
    mark_used(slot);
    stats_.bytes_loaded += bytes;

    return s.device_ptr;
}

// ---------------------------------------------------------------------------
// 投机预取（池内部实现）
//
// 为什么必须实现在池里：ensure_resident 依赖「拷贝流 == 消费流」的隐式顺序
// （见上面对 cudaMemcpyAsync 的注释），并在拷贝后立刻把槽标 Resident。
// 从外部用外来流驱动它，顺序保证消失 -> 消费者读未填完的槽 -> 驱动层踩内存
// （实测 nvcuda64.dll 0xc0000005）。
//
// 这里：池自己一条预取流 + 每槽一个事件 + 一把锁 + **只写空闲槽**。
// ---------------------------------------------------------------------------
void ExpertResidentPool::prefetch_async(int32_t layer, int32_t expert,
                                        int32_t tag, const void* src,
                                        int64_t bytes) {
    if (!ready() || src == nullptr || bytes <= 0 ||
        bytes > cfg_.slot_bytes) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const Key k{layer, expert, tag};
    if (index_.find(k) != index_.end()) {
        return;   // 已经有了（不管 Resident 还是 Prefetching），不重复搬
    }
    // ★ 只在**专用保留区**里找槽：区间 [n_slots - prefetch_slots, n_slots)
    //
    // 这样预取既不会挤掉确定性数据的槽，也不用扫整个池（O(1972) -> O(18)）。
    // 保留区满了就驱逐保留区里最久没用的那个（它本来就是投机的）。
    const int32_t lo = (cfg_.prefetch_slots > 0 &&
                        cfg_.prefetch_slots < cfg_.n_slots)
                           ? cfg_.n_slots - cfg_.prefetch_slots
                           : cfg_.n_slots;
    int32_t slot = -1;
    int32_t victim = -1;
    int32_t victim_last = -1;
    for (int32_t i = lo; i < cfg_.n_slots; ++i) {
        auto& si = slots_[static_cast<size_t>(i)];
        if (si.state == SlotState::Empty) {
            slot = i;
            break;
        }
        if (si.state == SlotState::Prefetching) {
            continue;   // 别抢正在飞的
        }
        if (victim < 0 ||
            static_cast<int32_t>(si.last_used) < victim_last) {
            victim = i;
            victim_last = static_cast<int32_t>(si.last_used);
        }
    }
    if (slot < 0 && victim >= 0) {
        release_slot(victim);   // release_slot 内部会先等 Prefetching 的事件
        slot = victim;
        ++stats_.evictions;
    }
    if (slot < 0) {
        return;   // 专用区没位置，放弃（不影响正确性，只是少命中一次）
    }
    if (prefetch_stream_ == nullptr) {
        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) !=
            cudaSuccess) {
            return;
        }
        prefetch_stream_ = static_cast<void*>(st);
    }
    if (cudaSetDevice(cfg_.device) != cudaSuccess) {
        return;
    }
    auto& s = slots_[static_cast<size_t>(slot)];
    if (cudaMemcpyAsync(s.device_ptr, src, static_cast<size_t>(bytes),
                        cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(prefetch_stream_)) !=
        cudaSuccess) {
        return;
    }
    if (s.ev == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) !=
            cudaSuccess) {
            return;
        }
        s.ev = static_cast<void*>(ev);
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(s.ev),
                        static_cast<cudaStream_t>(prefetch_stream_)) !=
        cudaSuccess) {
        return;
    }
    s.layer = layer;
    s.expert = expert;
    s.tag = tag;
    s.state = SlotState::Prefetching;
    index_[k] = slot;
    mark_used(slot);
    stats_.bytes_loaded += bytes;
}

void ExpertResidentPool::prefetch_sync() {
    if (prefetch_stream_ == nullptr) {
        return;
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(prefetch_stream_));
}

int32_t ExpertResidentPool::warm_from_heat(
    const ExpertHeat& heat,
    const std::function<bool(int32_t, int32_t, int32_t, const void**,
                             int64_t*)>& fetch,
    int32_t max_experts) {
    if (!ready() || !heat.warmed_up()) return 0;

    const auto ranked = heat.by_heat_desc();
    int32_t loaded = 0;
    for (const auto& le : ranked) {
        if (loaded >= max_experts) break;
        const int32_t l = le.first;
        const int32_t e = le.second;

        // 热区剩余槽位不足 3 个就停 —— 不能靠驱逐来腾位置，
        // 那会把刚装入的热专家挤掉，违背「优先保留热专家」的本意。
        const int32_t hot_lo = 0;
        const int32_t hot_hi = cfg_.partitioned() ? cfg_.hot_slots()
                                                  : cfg_.n_slots;
        int32_t free_slots = 0;
        for (int32_t i = hot_lo; i < hot_hi; ++i) {
            if (slots_[static_cast<size_t>(i)].state == SlotState::Empty) {
                ++free_slots;
            }
        }
        if (free_slots < 3) break;

        // 一个专家有 3 个张量，全部装进去才算装入。
        //
        // 关键：必须直接写**热区**（zone 0）。
        // 早期版本调 ensure_resident，它在分区模式下装进计算区（zone 1），
        // 于是第一次 release_compute_zone 就把刚填的热专家清空了 ——
        // 表现为「装入 133 个」紧接着「热 0/xxx」。
        bool all_ok = true;
        int32_t fail_tag = -1;
        for (int32_t tag = 0; tag < 3; ++tag) {
            const void* src = nullptr;
            int64_t bytes = 0;
            if (!fetch(l, e, tag, &src, &bytes)) {
                all_ok = false;
                fail_tag = 100 + tag;   // 100+ = fetch 失败
                break;
            }
            if (!load_into_zone(0, l, e, tag, src, bytes, nullptr)) {
                all_ok = false;
                fail_tag = tag;         // 0-2 = 装载失败
                break;
            }
        }
        if (all_ok) {
            ++loaded;
        } else {
            ++stats_.warm_failed;
            // 安静累计，不打印：这个函数在加载期调用，
            // 输出会干扰测量。describe() 里汇总。
            if (fail_tag >= 100) ++stats_.warm_fetch_fail;
            else ++stats_.warm_load_fail;
            (void)fail_tag;
        }
    }

    // ---- 补充：候选耗尽但显存还有空槽 ----
    //
    // heat.by_heat_desc() 只返回访问过的专家。
    // 短序列下可能只有几百个候选，而显存能装更多，
    // 差额就被浪费了 —— 实测 4 GiB 池能装 341 个专家，
    // 但候选只有 413 个且部分失败，最终只装入 309 个。
    //
    // 补法：按层轮转，把每层尚未装入的专家按序号补进去。
    // 这样保证显存填满（用户要求「不要浪费显存」），
    // 而选中顺序仍是「热度优先，序号其次」。
    if (cfg_.partitioned()) {
        const int32_t hot_hi = cfg_.hot_slots();
        auto hot_free = [&]() -> int32_t {
            int32_t n = 0;
            for (int32_t i = 0; i < hot_hi; ++i) {
                if (slots_[static_cast<size_t>(i)].state == SlotState::Empty) {
                    ++n;
                }
            }
            return n;
        };
        if (hot_free() >= 3) {
            // 每层最多 4096 个专家（实际 384），逐层轮转
            const int32_t kMaxExperts = 4096;
            int32_t n_layers_seen = 0;
            for (const auto& le : ranked) {
                if (le.first + 1 > n_layers_seen) n_layers_seen = le.first + 1;
            }
            // 限制补充的工作量：每轮 40 层 x 3 次 H2D，
            // 空槽不多时没必要扫全部 384 轮。
            const int32_t free_at_start = hot_free();
            const int32_t want = free_at_start / 3;
            int32_t got = 0;
            bool progress = true;
            int32_t round = 0;
            while (progress && hot_free() >= 3 && round < kMaxExperts &&
                   got < want) {
                progress = false;
                for (int32_t l = 0; l < n_layers_seen; ++l) {
                    if (hot_free() < 3) break;
                    const int32_t e = round;
                    if (e >= kMaxExperts) continue;
                    if (index_.find(Key{l, e, 0}) != index_.end()) continue;

                    bool all_ok = true;
                    for (int32_t tag = 0; tag < 3; ++tag) {
                        const void* src = nullptr;
                        int64_t bytes = 0;
                        if (!fetch(l, e, tag, &src, &bytes)) {
                            all_ok = false;
                            break;
                        }
                        if (load_into_zone(0, l, e, tag, src, bytes,
                                           nullptr) == nullptr) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) {
                        ++loaded;
                        ++got;
                        progress = true;
                    }
                }
                ++round;
            }
        }
    }

    return loaded;
}

void ExpertResidentPool::begin_prefetch() {
    if (!cfg_.enable_prefetch) return;

    // 预取门槛：热区装载率不够时不预取。
    //
    // 用户原话「热专家全放进去才预取，或者设定一个预取的阈值」。
    // 热区没装满时，下个 token 的专家连热区都覆盖不全，
    // 预取的命中率必然低，白占 PCIe 带宽。
    if (cfg_.hot_fill_threshold > 0.0 && cfg_.partitioned()) {
        const int32_t h = cfg_.hot_slots();
        if (h > 0) {
            int32_t filled = 0;
            for (int32_t i = 0; i < h; ++i) {
                if (slots_[static_cast<size_t>(i)].state ==
                    SlotState::Resident) {
                    ++filled;
                }
            }
            const double ratio =
                static_cast<double>(filled) / static_cast<double>(h);
            if (ratio < cfg_.hot_fill_threshold) {
                ++stats_.prefetch_skipped_low_fill;
                return;
            }
        }
    }

    prefetching_ = true;
    yield_requested_ = false;
    ++prefetch_epoch_;
    prefetched_.clear();
}

bool ExpertResidentPool::step_prefetch(int32_t layer, int32_t expert,
                                       int32_t tag, const void* src,
                                       int64_t bytes, std::string* error) {
    if (!prefetching_) return false;
    if (yield_requested_) return false;   // 有确定性请求，立即让路
    if (bytes <= 0 || bytes > cfg_.slot_bytes) return false;

    // 已在池里就不搬
    if (index_.find(Key{layer, expert, tag}) != index_.end()) return false;

    int32_t slot = find_free_slot();
    if (slot < 0) {
        // 预取不驱逐：只在有空槽时搬。
        // 驱逐是确定性请求才做的事，预取抢槽会把热专家挤掉。
        return false;
    }

    auto& s = slots_[static_cast<size_t>(slot)];
    s.state = SlotState::Prefetching;

    if (cudaSetDevice(cfg_.device) != cudaSuccess) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: cudaSetDevice 失败";
        return false;
    }
    if (cudaMemcpy(s.device_ptr, src, static_cast<size_t>(bytes),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        s.state = SlotState::Empty;
        if (error) *error = "ResidentPool: 预取 H2D 失败";
        return false;
    }

    s.layer = layer;
    s.expert = expert;
    s.state = SlotState::Resident;
    index_[Key{layer, expert, tag}] = slot;
    mark_used(slot);

    ++stats_.prefetch_started;
    ++stats_.prefetch_completed;
    stats_.bytes_prefetched += bytes;

    prefetched_[layer].push_back(expert);
    return true;
}

void ExpertResidentPool::finish_prefetch(int32_t layer,
                                         const std::vector<int32_t>& routed,
                                         std::vector<int32_t>* still_needed) {
    if (!prefetching_) return;
    prefetching_ = false;

    // 本层预取了哪些
    std::vector<int32_t> got;
    auto pit = prefetched_.find(layer);
    if (pit != prefetched_.end()) got = pit->second;

    // 真值集合
    auto in_routed = [&](int32_t e) {
        for (int32_t r : routed) {
            if (r == e) return true;
        }
        return false;
    };

    // 1. 命中的预取
    for (int32_t e : got) {
        if (in_routed(e)) ++stats_.prefetch_hits;
    }

    // 2. 预测错的：释放槽位，让给真需要的
    for (int32_t e : got) {
        if (in_routed(e)) continue;   // 猜对了，留着
        auto it = index_.find(Key{layer, e});
        if (it == index_.end()) continue;
        const int32_t slot = it->second;
        release_slot(slot);
        ++stats_.prefetch_wasted;
    }

    // 3. 真需要但还没常驻的
    if (still_needed) {
        still_needed->clear();
        for (int32_t r : routed) {
            if (index_.find(Key{layer, r}) == index_.end()) {
                still_needed->push_back(r);
            }
        }
    }

    prefetched_.erase(layer);
}

std::string ExpertResidentPool::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(1);
    if (!ready()) {
        os << "常驻专家池: 未初始化\n";
        return os.str();
    }

    int32_t resident = 0, loading = 0, free_s = 0;
    int32_t prefetching = 0;
    for (const auto& s : slots_) {
        if (s.state == SlotState::Resident) ++resident;
        else if (s.state == SlotState::Loading) ++loading;
        else if (s.state == SlotState::Prefetching) ++prefetching;
        else ++free_s;
    }

    os << "常驻专家池: " << slots_.size() << " 槽 x "
       << (cfg_.slot_bytes >> 20) << " MiB = "
       << ((static_cast<int64_t>(slots_.size()) * cfg_.slot_bytes) >> 20)
       << " MiB\n";
    os << "  常驻 " << resident << ", 空闲 " << free_s << ", 加载中 " << loading
       << ", 预取中 " << prefetching << "\n";

    os << "  确定性: 请求 " << stats_.deterministic_loads << ", 命中 "
       << stats_.deterministic_hits << "\n";
    os << "  预取: 完成 " << stats_.prefetch_completed << ", 命中 "
       << stats_.prefetch_hits << " (" << (stats_.prefetch_accuracy() * 100.0)
       << "%), 浪费 " << stats_.prefetch_wasted << ", 让路 "
       << stats_.prefetch_aborted << "\n";
    os << "  驱逐 " << stats_.evictions << ", 载入 "
       << (static_cast<double>(stats_.bytes_loaded) / (1024.0 * 1024.0))
       << " MiB, 预取 "
       << (static_cast<double>(stats_.bytes_prefetched) / (1024.0 * 1024.0))
       << " MiB\n";
    return os.str();
}

}  // namespace dsv41
