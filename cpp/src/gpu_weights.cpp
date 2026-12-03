// ============================================================================
// gpu_weights.cpp
// ============================================================================
#include "gpu_weights.hpp"

#include <algorithm>
#include <chrono>
#include <vector>

#include <cstring>
#include <sstream>

#ifdef DSV41_WITH_CUDA
#include <cuda_runtime.h>

#include "cuda/gemv_f32.cuh"
#include "cuda/gemv_iq2.cuh"
#include "cuda/gemv_iq2xs.cuh"
#include "cuda/gemv_q8.cuh"
#include "cuda/gemv_qk.cuh"
#include "cuda/iq1s.cuh"
#endif

namespace dsv41 {

namespace {

/// gpu_matvec 的临时缓冲池（文件级）。
///
/// 每条 gpu_matvec 需要 d_x（n_in float）与 d_y（n_out float）。
/// 原来每次都 cudaMalloc + cudaFree，实测 1081 次/token，
/// driver 的分配/释放同步开销远超 kernel 本身。
/// 这里按「设备 + 尺寸」复用，容量不足才重新分配。
///
/// 单线程使用（推理主循环是单线程），不需要加锁。
struct ScratchBuf {
    void*   ptr = nullptr;
    size_t  bytes = 0;
    int32_t device = -1;
};

// 记住上次真正设置的设备。
//
// 为什么需要：实测 cudaSetDevice 被频繁调用会让 GPU 掉到 300 MHz
// （diag_clock_memcpy 的 F 组：只调 cudaSetDevice(0)，不跨卡，也掉）。
// 推理引擎每 token 约 550 次 gpu_matvec，每次都调，是降频的根因。
//
// thread_local：不同线程的当前设备独立，缓存也独立。
thread_local int32_t g_cur_dev = -1;

/// 只在设备真的变化时才调 cudaSetDevice。
inline cudaError_t set_device_cached(int32_t dev) {
    if (dev < 0) return cudaErrorInvalidDevice;
    if (g_cur_dev == dev) return cudaSuccess;
    const cudaError_t e = cudaSetDevice(dev);
    if (e == cudaSuccess) g_cur_dev = dev;
    return e;
}

std::vector<ScratchBuf> g_scratch_x;
std::vector<ScratchBuf> g_scratch_y;
std::vector<ScratchBuf> g_scratch_z;   // gpu_swiglu_ffn 的 up 输出
std::vector<ScratchBuf> g_scratch_w;   // gpu_swiglu_ffn 的 down 输出

/// gpu_swiglu_ffn 的 host 侧缓冲（单线程推理，复用）
std::vector<float> g_ffn_host;
std::vector<float> g_ffn_host2;
std::vector<float> g_ffn_act;

/// gpu_matvec 专用流（惰性创建，非阻塞，避免与默认流隐式同步）
///
/// 为什么需要它：
///   原来所有 GEMV 都走默认流 + cudaDeviceSynchronize。
///   每次全设备同步会打断其他 GPU 工作，1081 次/token 累积成主要开销。
///   用专用流后，D2H 拷贝本身就按程序序等待前面的 kernel，
///   不需要显式全设备同步。
///
/// 必须**每设备一条**：CUDA stream 绑定创建它的设备，
/// 跨设备复用会触发隐式同步。
/// 实测双卡时用单条全局 stream，单 token 从 1.95 s 退化到 70 s。
constexpr int32_t kMaxStreamDevices = 16;
cudaStream_t g_matvec_streams[kMaxStreamDevices] = {};

}  // namespace

cudaStream_t matvec_stream() {
    // 用当前设备的 stream；未初始化则在该设备上创建
    int32_t dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    if (dev < 0 || dev >= kMaxStreamDevices) return nullptr;

    if (g_matvec_streams[dev] == nullptr) {
        // 用 cudaStreamDefault（属于 legacy default stream 的同步域），
        // 不是 cudaStreamNonBlocking。
        //
        // NonBlocking 流上的 kernel 与默认流上的 cudaMemcpy 之间
        // 没有任何顺序保证。实测（probe_sync）：
        //   NonBlocking 流上跑一个 110 ms 的 kernel，默认流的 8 MiB
        //   cudaMemcpy 在 1.97 ms 就返回了，完全不等；
        //   换成 Default 流则等待 109.71 ms。
        //
        // 后果：专家权重被下一份数据覆盖时 GEMV 还在读，
        //       单卡连跑的错误率高达 53%（15 次里 8 次错，含 1 次全 NaN）。
        //
        // 性能代价经实测在噪声内（中位数 2.16 vs 2.14 s/token，+0.9%），
        // 而正确率从约 47% 提升到 100%。
        if (cudaStreamCreateWithFlags(&g_matvec_streams[dev],
                                      cudaStreamDefault) != cudaSuccess) {
            return nullptr;
        }
    }
    return g_matvec_streams[dev];
}

namespace {

void* scratch_get(std::vector<ScratchBuf>* pool, int32_t device, size_t need) {
    if (!pool) return nullptr;
    if (need == 0) need = 1;

    // 同设备、足够大就复用
    for (auto& s : *pool) {
        if (s.device == device && s.bytes >= need && s.ptr) return s.ptr;
    }

    ScratchBuf ns;
    ns.device = device;
    ns.bytes = need * 2;   // 留余量，减少后续重分配
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    if (cudaMalloc(&ns.ptr, ns.bytes) != cudaSuccess) {
        ns.bytes = need;
        if (cudaMalloc(&ns.ptr, ns.bytes) != cudaSuccess) return nullptr;
    }
    pool->push_back(ns);
    return ns.ptr;
}

}  // namespace



namespace {

/// 该类型每行的字节数（与 QuantWeight::row_bytes 一致）
int64_t row_bytes_of(int32_t type_id, int64_t n_in) {
    int64_t be = 0, bb = 0;
    if (!ggml_block_info(static_cast<GgmlType>(type_id), &be, &bb)) return 0;
    if (be <= 0 || n_in % be != 0) return 0;
    return (n_in / be) * bb;
}

}  // namespace

bool gpu_scratch_reserve(int32_t device, int32_t max_floats) {
#ifdef DSV41_WITH_CUDA
    if (max_floats <= 0) return false;
    const size_t need = static_cast<size_t>(max_floats) * sizeof(float);
    return scratch_get(&g_scratch_x, device, need) != nullptr &&
           scratch_get(&g_scratch_y, device, need) != nullptr &&
           scratch_get(&g_scratch_z, device, need) != nullptr &&
           scratch_get(&g_scratch_w, device, need) != nullptr;
#else
    (void)device;
    (void)max_floats;
    return false;
#endif
}

int64_t probe_h2d_bandwidth(int32_t device, int64_t bytes) {
#ifdef DSV41_WITH_CUDA
    if (set_device_cached(device) != cudaSuccess) return 0;
    if (bytes <= 0) bytes = 8LL << 20;

    void* d = nullptr;
    if (cudaMalloc(&d, static_cast<size_t>(bytes)) != cudaSuccess) return 0;

    std::vector<uint8_t> h(static_cast<size_t>(bytes), 1);

    // 唤醒：GPU 空闲时处于 P8/300MHz，冷启动的第一次传输会跑在低频率上。
    // 实测驱动约 5 秒才判定 idle，但升频也要 1-2 秒，
    // 所以先跑约 300 ms 的持续传输，确保进入 P0。
    {
        const auto w0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0)
                   .count() < 0.30) {
            cudaMemcpy(d, h.data(), static_cast<size_t>(bytes),
                       cudaMemcpyHostToDevice);
        }
        cudaDeviceSynchronize();
    }

    // 测量：3 轮 x 8 次，全部样本取中位数。
    //
    // 原来只测 1 轮 16 次取后 8 次平均，
    // 实测同一张卡连续三次探测得到 2.24 / 4.28 / 2.92 GB/s，
    // 波动 1.9 倍，导致角色判定完全由噪声决定。
    // 扩大到 24 个样本取中位数，抗噪能力好得多。
    const int ROUNDS = 3;
    const int PER_ROUND = 8;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(ROUNDS * PER_ROUND));
    for (int r = 0; r < ROUNDS; ++r) {
        for (int i = 0; i < PER_ROUND; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            cudaMemcpy(d, h.data(), static_cast<size_t>(bytes),
                       cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(
                std::chrono::duration<double>(t1 - t0).count());
        }
    }

    cudaFree(d);

    if (samples.empty()) return 0;
    std::sort(samples.begin(), samples.end());
    const double sec = samples[samples.size() / 2];
    if (sec <= 0.0) return 0;
    return static_cast<int64_t>(static_cast<double>(bytes) / sec);
#else
    (void)device;
    (void)bytes;
    return 0;
#endif
}

bool gpu_gemv_supported(int32_t type_id) {
    switch (type_id) {
        case 19:   // IQ1_S
        case 16:   // IQ2_XXS —— 层 20-39 的专家（后 20 层全靠它）
        case 17:   // IQ2_XS  —— GSQ-RCO-IQ2_XS 的专家（27 个张量）
        case 22:   // IQ2_S   —— 同一模型（16 个张量，层 8 的 down）
        case 18:   // IQ3_XXS —— 同一模型（blk.23.ffn_down_exps）
        case 8:    // Q8_0  -- shexp 在层 14-26 是 Q8_0
        case 14:   // Q6_K
        case 13:   // Q5_K
        case 0:    // F32  —— kernel 存在，但 gate_inp 故意不挂（见 moe_forward）
        case 30:   // BF16
            return true;
        default:
            return false;
    }
}

GpuWeightStore::~GpuWeightStore() { shutdown(); }

bool GpuWeightStore::init(const std::vector<int32_t>& devices,
                          int64_t reserved_per_gpu, std::string* error) {
    shutdown();

    if (devices.empty()) return true;   // 不使用 GPU，合法

#ifndef DSV41_WITH_CUDA
    if (error) *error = "本次构建未启用 CUDA";
    return false;
#else
    int n_dev = 0;
    cudaError_t e = cudaGetDeviceCount(&n_dev);
    if (e != cudaSuccess || n_dev == 0) {
        if (error) *error = std::string("无 CUDA 设备: ") + cudaGetErrorString(e);
        return false;
    }

    reserved_per_gpu_ = (reserved_per_gpu > 0) ? reserved_per_gpu : 0;
    devices_ = devices;
    stats_.clear();
    stats_.reserve(devices.size());

    for (int32_t d : devices_) {
        if (d < 0 || d >= n_dev) {
            if (error) *error = "设备编号越界: " + std::to_string(d);
            shutdown();
            return false;
        }
        cudaDeviceProp prop{};
        e = cudaGetDeviceProperties(&prop, d);
        if (e != cudaSuccess) {
            if (error) {
                *error = std::string("取设备属性失败: ") + cudaGetErrorString(e);
            }
            shutdown();
            return false;
        }

        GpuDeviceStats st;
        st.device = d;
        st.total_bytes = static_cast<int64_t>(prop.totalGlobalMem);
        st.reserved_bytes = reserved_per_gpu_;
        st.used_bytes = 0;
        st.n_tensors = 0;
        stats_.push_back(st);
    }
    return true;
#endif
}

void GpuWeightStore::shutdown() {
#ifdef DSV41_WITH_CUDA
    for (auto& kv : tensors_) {
        if (kv.second.device_ptr) {
            cudaSetDevice(kv.second.device);
            cudaFree(kv.second.device_ptr);
        }
    }
#endif
    tensors_.clear();
    slice_pool_.clear();
    devices_.clear();
    stats_.clear();
    uploads_ = 0;
    uploaded_ = 0;
}

int32_t GpuWeightStore::pick_device(int64_t bytes) const {
    // 按「剩余空间的比例」选卡，而不是「剩余绝对字节最多」。
    //
    // 为什么改：原来是「装满一张再溢出到下一张」。
    // 实测后果是卡0 装到 5005 MiB 就饱和，之后整个加载阶段
    // （40 多秒）完全没有 GPU 工作，被驱动按 idle 降到 300 MHz
    // （clocks_throttle_reasons = 0x1 GpuIdle）。
    // 降频后整个推理都跑在 300 MHz 上，性能差约 5 倍。
    //
    // 改成按比例后，两张卡的 used/total 大致同步增长，
    // 全程都有负载。总容量不变，显存利用率没有损失。
    int32_t best = -1;
    double best_ratio = -1.0;
    for (size_t i = 0; i < stats_.size(); ++i) {
        const int64_t free_b = stats_[i].free_bytes();
        if (free_b < bytes) continue;
        const int64_t total = stats_[i].total_bytes - stats_[i].reserved_bytes;
        if (total <= 0) continue;
        const double ratio =
            static_cast<double>(free_b) / static_cast<double>(total);
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

const GpuTensor* GpuWeightStore::ensure(const GgufLoader& loader,
                                        const std::string& name,
                                        std::string* error,
                                        int32_t prefer_device) {
    if (!ready()) return nullptr;

    auto it = tensors_.find(name);
    if (it != tensors_.end()) return &it->second;

    const TensorRef* t = loader.find(name);
    if (!t) {
        if (error) *error = "找不到张量 " + name;
        return nullptr;
    }
    const int32_t tid = static_cast<int32_t>(t->type);
    if (!gpu_gemv_supported(tid)) {
        // 不是错误：不支持的类型由调用方走 CPU
        return nullptr;
    }

    const uint8_t* base = loader.data(*t);
    if (!base) return nullptr;

    int64_t n_in = 0, n_out = 1;
    if (t->shape.size() >= 1) n_in = t->shape[0];
    for (size_t i = 1; i < t->shape.size(); ++i) n_out *= t->shape[i];

    const int64_t rb = row_bytes_of(tid, n_in);
    if (rb <= 0) return nullptr;
    const int64_t bytes = rb * n_out;
    if (bytes <= 0) return nullptr;

    // 调用方没指定时，按角色自动选卡。
    //
    // 规则：张量名含 "_exps" 的是流式路由专家 -> 高带宽卡；
    //      其余（路由层 gate_inp、共享专家 shexp、注意力、embedding）
    //      是常驻权重 -> 低带宽卡。
    if (prefer_device < 0) {
        const bool is_stream_expert =
            name.find("_exps") != std::string::npos;
        prefer_device = is_stream_expert ? stream_device_ : resident_device_;
    }

    // 选卡顺序：
    //   1) 角色卡（常驻 -> 低带宽，流式专家 -> 高带宽）
    //   2) 角色卡放不下时**溢出到其他卡** —— 不能浪费显存
    //
    // 用户的完整要求是「先按角色分卡，剩下的显存填满专家」，
    // 所以角色优先但允许溢出，而不是放不下就失败。
    int32_t slot = -1;
    if (prefer_device >= 0) {
        for (size_t i = 0; i < stats_.size(); ++i) {
            if (stats_[i].device != prefer_device) continue;
            if (stats_[i].free_bytes() >= bytes) {
                slot = static_cast<int32_t>(i);
            }
            break;
        }
    }
    if (slot < 0) {
        // 溢出：在剩余空间最大的卡上放
        slot = pick_device(bytes);
    }
    if (slot < 0 && error) {
        *error = "显存不足，需要 " + std::to_string(bytes) + " 字节";
    }
    if (slot < 0) {
        if (error) {
            *error = "显存不足，需要 " + std::to_string(bytes) + " 字节";
        }
        return nullptr;
    }

    GpuTensor gt;
    gt.bytes = bytes;
    gt.device = devices_[static_cast<size_t>(slot)];
    gt.type_id = tid;
    gt.n_in = n_in;
    gt.n_out = n_out;
    gt.pinned = true;

#ifdef DSV41_WITH_CUDA
    cudaError_t e = cudaSetDevice(gt.device);
    if (e != cudaSuccess) {
        if (error) *error = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
        return nullptr;
    }
    e = cudaMalloc(&gt.device_ptr, static_cast<size_t>(bytes));
    if (e != cudaSuccess) {
        if (error) *error = std::string("cudaMalloc: ") + cudaGetErrorString(e);
        return nullptr;
    }
    e = cudaMemcpy(gt.device_ptr, base, static_cast<size_t>(bytes),
                   cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        cudaFree(gt.device_ptr);
        if (error) *error = std::string("cudaMemcpy: ") + cudaGetErrorString(e);
        return nullptr;
    }
#else
    return nullptr;
#endif

    stats_[static_cast<size_t>(slot)].used_bytes += bytes;
    ++stats_[static_cast<size_t>(slot)].n_tensors;
    ++uploads_;
    uploaded_ += bytes;

    auto ins = tensors_.emplace(name, gt);
    return &ins.first->second;
}

bool GpuWeightStore::ensure_slice_views(const GgufLoader& loader,
                                          const std::string& name,
                                          int32_t n_slices,
                                          int64_t slice_rows,
                                          std::vector<GpuTensor>* out,
                                          std::string* error,
                                          int32_t prefer_device) {
    if (!out || n_slices <= 0 || slice_rows <= 0) return false;
    out->clear();

    // 先把整张量上传（ensure 是幂等的）
    const GpuTensor* whole = ensure(loader, name, error, prefer_device);
    if (!whole) return false;

    const int64_t rb = row_bytes_of(whole->type_id, whole->n_in);
    if (rb <= 0) return false;

    const int64_t slice_bytes = rb * slice_rows;
    if (slice_bytes * n_slices > whole->bytes) {
        if (error) *error = "切片总字节超过张量";
        return false;
    }

    out->reserve(static_cast<size_t>(n_slices));
    for (int32_t i = 0; i < n_slices; ++i) {
        GpuTensor t = *whole;
        t.device_ptr = static_cast<uint8_t*>(whole->device_ptr) +
                       static_cast<int64_t>(i) * slice_bytes;
        t.bytes = slice_bytes;
        t.n_out = slice_rows;
        out->push_back(t);
    }
    return true;
}

bool GpuWeightStore::hold_slice_views(const GgufLoader& loader,
                                     const std::string& name,
                                     int32_t n_slices, int64_t slice_rows,
                                     const GpuTensor** out, std::string* error,
                                     int32_t prefer_device) {
    if (!out || n_slices <= 0 || slice_rows <= 0) return false;

    // 已建立则直接返回同一组指针
    auto it = slice_pool_.find(name);
    if (it != slice_pool_.end()) {
        if (static_cast<int32_t>(it->second.size()) != n_slices) return false;
        for (int32_t i = 0; i < n_slices; ++i) {
            out[i] = &it->second[static_cast<size_t>(i)];
        }
        return true;
    }

    std::vector<GpuTensor> views;
    if (!ensure_slice_views(loader, name, n_slices, slice_rows, &views, error,
                            prefer_device)) {
        return false;
    }

    // 移入池中，之后不再改动这个 vector，指针保持有效
    auto ins = slice_pool_.emplace(name, std::move(views));
    auto& stored = ins.first->second;
    for (int32_t i = 0; i < n_slices; ++i) {
        out[i] = &stored[static_cast<size_t>(i)];
    }
    return true;
}

bool GpuWeightStore::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const GpuTensor* GpuWeightStore::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

int64_t GpuWeightStore::used_bytes() const noexcept {
    int64_t s = 0;
    for (const auto& st : stats_) s += st.used_bytes;
    return s;
}

void GpuWeightStore::clear() { shutdown(); }

std::string GpuWeightStore::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    if (!ready()) {
        os << "GPU 权重存储: 未启用\n";
        return os.str();
    }
    os << "GPU 权重存储: " << devices_.size() << " 张卡, 已常驻 "
       << tensors_.size() << " 个张量, "
       << static_cast<double>(used_bytes()) / (1024.0 * 1024.0) << " MiB\n";
    for (const auto& st : stats_) {
        os << "  卡 " << st.device << ": 用 "
           << static_cast<double>(st.used_bytes) / (1024.0 * 1024.0) << " / "
           << static_cast<double>(st.total_bytes) / (1024.0 * 1024.0)
           << " MiB (保留 "
           << static_cast<double>(st.reserved_bytes) / (1024.0 * 1024.0)
           << "), " << st.n_tensors << " 个张量\n";
    }
    os << "  上传 " << uploads_ << " 次, "
       << static_cast<double>(uploaded_) / (1024.0 * 1024.0) << " MiB\n";
    return os.str();
}

bool gpu_matvec(const GpuTensor& t, const float* x, float* y,
                std::string* error) {
    if (!t.device_ptr || !x || !y) {
        if (error) *error = "gpu_matvec 参数无效";
        return false;
    }
    if (!gpu_gemv_supported(t.type_id)) {
        if (error) *error = "类型不支持 GPU GEMV";
        return false;
    }

#ifdef DSV41_WITH_CUDA
    // 用缓存版：同一层内设备不变，跳过绝大多数调用
    cudaError_t e = set_device_cached(t.device);
    if (e != cudaSuccess) {
        if (error) *error = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
        return false;
    }

    const size_t xb = static_cast<size_t>(t.n_in) * sizeof(float);
    const size_t yb = static_cast<size_t>(t.n_out) * sizeof(float);

    // 从池里取，不再每次 malloc（1081 次/token 的 malloc/free 是纯开销）
    auto* d_x = static_cast<float*>(scratch_get(&g_scratch_x, t.device, xb));
    if (!d_x) {
        if (error) *error = "gpu_matvec: 取 x 缓冲失败";
        return false;
    }
    auto* d_y = static_cast<float*>(scratch_get(&g_scratch_y, t.device, yb));
    if (!d_y) {
        if (error) *error = "gpu_matvec: 取 y 缓冲失败";
        return false;
    }

    cudaStream_t st = matvec_stream();

    // H2D 排在专用流上（异步，但后面同一流上的 kernel 会按序等待）
    if (st) {
        cudaMemcpyAsync(d_x, x, xb, cudaMemcpyHostToDevice, st);
    } else {
        cudaMemcpy(d_x, x, xb, cudaMemcpyHostToDevice);
    }

    const int32_t n_rows = static_cast<int32_t>(t.n_out);
    const int32_t n_cols = static_cast<int32_t>(t.n_in);

    switch (t.type_id) {
        case 19: {
            cuda::GemvIq1sDesc d;
            d.weights = static_cast<const cuda::BlockIQ1S*>(t.device_ptr);
            d.x = d_x;
            d.y = d_y;
            d.n_rows = n_rows;
            d.n_cols = n_cols;
            e = cuda::gemv_iq1s(d, st);
            break;
        }
        case 14:
            e = cuda::gemv_q6k(static_cast<const cuda::BlockQ6K*>(t.device_ptr),
                               d_x, d_y, n_rows, n_cols, st);
            break;
        case 8:
            e = cuda::gemv_q8_0(
                static_cast<const cuda::BlockQ8_0G*>(t.device_ptr), d_x, d_y,
                n_rows, n_cols, st);
            break;
        case 13:
            e = cuda::gemv_q5k(static_cast<const cuda::BlockQ5K*>(t.device_ptr),
                               d_x, d_y, n_rows, n_cols, st);
            break;
        case 16:  // IQ2_XXS
            e = cuda::gemv_iq2_xxs(
                static_cast<const cuda::BlockIQ2XXS*>(t.device_ptr), d_x, d_y,
                n_rows, n_cols, st);
            break;
        case 17:  // IQ2_XS
            e = cuda::gemv_iq2_xs(
                static_cast<const cuda::BlockIQ2XS*>(t.device_ptr), d_x, d_y,
                n_rows, n_cols, st);
            break;
        case 22:  // IQ2_S
            e = cuda::gemv_iq2_s(
                static_cast<const cuda::BlockIQ2S*>(t.device_ptr), d_x, d_y,
                n_rows, n_cols, st);
            break;
        case 18:  // IQ3_XXS
            e = cuda::gemv_iq3_xxs(
                static_cast<const cuda::BlockIQ3XXS*>(t.device_ptr), d_x,
                d_y, n_rows, n_cols, st);
            break;
        case 0:   // F32：权重就是 float 数组
            e = cuda::gemv_f32(static_cast<const float*>(t.device_ptr), d_x,
                               d_y, n_rows, n_cols, st);
            break;
        case 30:  // BF16
            e = cuda::gemv_bf16(static_cast<const uint16_t*>(t.device_ptr),
                                d_x, d_y, n_rows, n_cols, st);
            break;
        default:
            e = cudaErrorInvalidValue;
            break;
    }

    // 不再 cudaDeviceSynchronize：D2H 在同一流上会自然等待前面的 kernel，
    // 而全设备同步会打断其他并行的 GPU 工作（实测是主要开销之一）。
    if (e == cudaSuccess) {
        if (st) {
            e = cudaMemcpyAsync(y, d_y, yb, cudaMemcpyDeviceToHost, st);
            if (e == cudaSuccess) e = cudaStreamSynchronize(st);
        } else {
            e = cudaMemcpy(y, d_y, yb, cudaMemcpyDeviceToHost);
        }
    }

    // 缓冲归还池里，不释放

    if (e != cudaSuccess) {
        if (error) *error = std::string("gemv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
#else
    (void)error;
    return false;
#endif
}

bool gpu_matvec_group(const GpuTensor* const* weights, int32_t n,
                      const float* const* xs, float* const* ys,
                      std::string* error) {
    if (!weights || !xs || !ys || n <= 0) {
        if (error) *error = "gpu_matvec_group 参数无效";
        return false;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (!weights[i] || !weights[i]->device_ptr || !xs[i] || !ys[i]) {
            if (error) *error = "gpu_matvec_group 第 " + std::to_string(i) +
                                " 项无效";
            return false;
        }
        if (!gpu_gemv_supported(weights[i]->type_id)) {
            if (error) *error = "gpu_matvec_group 第 " + std::to_string(i) +
                                " 项类型不支持";
            return false;
        }
    }

#ifdef DSV41_WITH_CUDA
    // 所有组必须在同一张卡上，否则流无法共用
    const int32_t dev = weights[0]->device;
    for (int32_t i = 1; i < n; ++i) {
        if (weights[i]->device != dev) {
            if (error) *error = "gpu_matvec_group 权重跨卡";
            return false;
        }
    }
    cudaError_t e = set_device_cached(dev);
    if (e != cudaSuccess) {
        if (error) *error = std::string("cudaSetDevice: ") +
                            cudaGetErrorString(e);
        return false;
    }

    cudaStream_t st = matvec_stream();

    // 每组独立缓冲，但**跨调用复用**。
    //
    // 原来每次调用都 cudaMalloc/cudaFree：wo_a 分 8 组，每层 16 次、
    // 每 token 640 次。实测 cudaMalloc+Free 一次 2.3 MB 要 0.674 ms，
    // 小块的固定开销也在百微秒量级，累积起来就是 attn_wo 那 211 ms 的大头。
    //
    // 清理路径不再 free：这些块很小（wo_a 一组 x 16 KB + y 4 KB），
    // 留着复用比反复申请划算。
    static std::vector<float*> g_dx;
    static std::vector<float*> g_dy;
    static std::vector<size_t> g_capx;
    static std::vector<size_t> g_capy;
    const size_t need = static_cast<size_t>(n);
    if (g_dx.size() < need) {
        g_dx.resize(need, nullptr);
        g_dy.resize(need, nullptr);
        g_capx.resize(need, 0);
        g_capy.resize(need, 0);
    }
    for (int32_t i = 0; i < n; ++i) {
        const size_t xb = static_cast<size_t>(weights[i]->n_in) * sizeof(float);
        const size_t yb = static_cast<size_t>(weights[i]->n_out) * sizeof(float);
        const size_t k = static_cast<size_t>(i);
        if (g_capx[k] < xb) {
            if (g_dx[k] != nullptr) cudaFree(g_dx[k]);
            g_dx[k] = nullptr;
            if (cudaMalloc(&g_dx[k], xb) != cudaSuccess) {
                g_capx[k] = 0;
                if (error) *error = "gpu_matvec_group: x 分配失败";
                return false;
            }
            g_capx[k] = xb;
        }
        if (g_capy[k] < yb) {
            if (g_dy[k] != nullptr) cudaFree(g_dy[k]);
            g_dy[k] = nullptr;
            if (cudaMalloc(&g_dy[k], yb) != cudaSuccess) {
                g_capy[k] = 0;
                if (error) *error = "gpu_matvec_group: y 分配失败";
                return false;
            }
            g_capy[k] = yb;
        }
    }
    std::vector<float*> dx(g_dx.begin(), g_dx.begin() + n);
    std::vector<float*> dy(g_dy.begin(), g_dy.begin() + n);

    // ---- 快速路径：所有组形状相同 -> 合并成 1 次 pinned H2D + 1 次 D2H ----
    //
    // 动机：wo_a 是 8 组 4096x1024，实测 2.16 ms/层（0.27 ms/组），
    // 而按 wo_b 的速率（111 GB/s）kernel 本身只要 0.21 ms/层。
    // 试过 5 种 launch 配置结果完全相同 -> 不是并行度问题，是 per-launch 固定开销。
    // 8 组的 xs[i]/ys[i] 都指向 pageable host 内存，cudaMemcpyAsync 对 pageable
    // 会强制走同步暂存路径，16 次传输的固定成本就是这么来的。
    // 默认开（实测 wo_a 中位 96.6 -> 84.7 ms，三对全同向，且波动从 87~113 收到 83~86）。
    // DSV41_NO_GROUP_BATCH=1 可退回旧的 8 次 pageable 传输。
    static const bool kBatch = [] {
        return std::getenv("DSV41_NO_GROUP_BATCH") == nullptr;
    }();
    bool same_shape = (n > 1 && n <= 8);
    for (int32_t i = 1; same_shape && i < n; ++i) {
        if (weights[i]->n_in != weights[0]->n_in ||
            weights[i]->n_out != weights[0]->n_out) {
            same_shape = false;
        }
    }
    if (kBatch && same_shape) {
        const size_t xb = static_cast<size_t>(weights[0]->n_in) * sizeof(float);
        const size_t yb = static_cast<size_t>(weights[0]->n_out) * sizeof(float);
        const size_t xtot = xb * static_cast<size_t>(n);
        const size_t ytot = yb * static_cast<size_t>(n);

        static float* h_x = nullptr;   // pinned
        static float* h_y = nullptr;   // pinned
        static size_t  cap_x = 0, cap_y = 0;
        static void*   d_xa = nullptr;
        static void*   d_ya = nullptr;
        static size_t  cap_dx = 0, cap_dy = 0;

        if (cap_x < xtot) {
            if (h_x != nullptr) cudaFreeHost(h_x);
            h_x = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_x), xtot,
                              cudaHostAllocDefault) != cudaSuccess) {
                h_x = nullptr; cap_x = 0;
            } else {
                cap_x = xtot;
            }
        }
        if (h_x != nullptr && cap_y < ytot) {
            if (h_y != nullptr) cudaFreeHost(h_y);
            h_y = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_y), ytot,
                              cudaHostAllocDefault) != cudaSuccess) {
                h_y = nullptr; cap_y = 0;
            } else {
                cap_y = ytot;
            }
        }
        if (h_x != nullptr && h_y != nullptr &&
            (d_xa == nullptr || cap_dx < xtot)) {
            if (d_xa != nullptr) cudaFree(d_xa);
            d_xa = nullptr;
            if (cudaMalloc(&d_xa, xtot) != cudaSuccess) { d_xa = nullptr; cap_dx = 0; }
            else { cap_dx = xtot; }
        }
        if (h_x != nullptr && h_y != nullptr && d_xa != nullptr &&
            (d_ya == nullptr || cap_dy < ytot)) {
            if (d_ya != nullptr) cudaFree(d_ya);
            d_ya = nullptr;
            if (cudaMalloc(&d_ya, ytot) != cudaSuccess) { d_ya = nullptr; cap_dy = 0; }
            else { cap_dy = ytot; }
        }
        if (h_x != nullptr && h_y != nullptr && d_xa != nullptr &&
            d_ya != nullptr) {
            // 拼 8 段输入到一块 pinned
            for (int32_t i = 0; i < n; ++i) {
                std::memcpy(h_x + static_cast<size_t>(i) * (xb / sizeof(float)),
                            xs[i], xb);
            }
            cudaError_t eb = cudaSuccess;
            if (st) {
                eb = cudaMemcpyAsync(d_xa, h_x, xtot, cudaMemcpyHostToDevice, st);
            } else {
                eb = cudaMemcpy(d_xa, h_x, xtot, cudaMemcpyHostToDevice);
            }
            if (eb == cudaSuccess) {
                bool kok = true;
                for (int32_t i = 0; i < n && kok; ++i) {
                    const GpuTensor& t = *weights[i];
                    const float* dxp =
                        static_cast<const float*>(d_xa) + static_cast<int64_t>(i) * (xb / sizeof(float));
                    float* dyp =
                        static_cast<float*>(d_ya) + static_cast<int64_t>(i) * (yb / sizeof(float));
                    cudaError_t ei = cudaSuccess;
                    switch (t.type_id) {
                        case 13:
                            ei = cuda::gemv_q5k(
                                static_cast<const cuda::BlockQ5K*>(t.device_ptr),
                                dxp, dyp, static_cast<int32_t>(t.n_out),
                                static_cast<int32_t>(t.n_in), st);
                            break;
                        case 14:
                            ei = cuda::gemv_q6k(
                                static_cast<const cuda::BlockQ6K*>(t.device_ptr),
                                dxp, dyp, static_cast<int32_t>(t.n_out),
                                static_cast<int32_t>(t.n_in), st);
                            break;
                        case 8:
                            ei = cuda::gemv_q8_0(
                                static_cast<const cuda::BlockQ8_0G*>(t.device_ptr),
                                dxp, dyp, static_cast<int32_t>(t.n_out),
                                static_cast<int32_t>(t.n_in), st);
                            break;
                        default:
                            ei = cudaErrorInvalidValue;
                            break;
                    }
                    if (ei != cudaSuccess) kok = false;
                }
                if (kok) {
                    if (st) {
                        // 一次 D2H 到 pinned，再一次 sync
                        if (cudaMemcpyAsync(h_y, d_ya, ytot,
                                            cudaMemcpyDeviceToHost, st) !=
                                cudaSuccess ||
                            cudaStreamSynchronize(st) != cudaSuccess) {
                            kok = false;
                        }
                    } else {
                        if (cudaMemcpy(h_y, d_ya, ytot,
                                       cudaMemcpyDeviceToHost) != cudaSuccess) {
                            kok = false;
                        }
                    }
                    if (kok) {
                        for (int32_t i = 0; i < n; ++i) {
                            std::memcpy(ys[i],
                                        h_y + static_cast<size_t>(i) * (yb / sizeof(float)),
                                        yb);
                        }
                        return true;
                    }
                }
            }
        }
        // 快速路径没走通就落到通用路径（不报错）
    }

    // 全部提交到同一流，不在中途同步
    for (int32_t i = 0; i < n; ++i) {
        const GpuTensor& t = *weights[i];
        const size_t xb = static_cast<size_t>(t.n_in) * sizeof(float);
        const int32_t nr = static_cast<int32_t>(t.n_out);
        const int32_t nc = static_cast<int32_t>(t.n_in);

        if (st) {
            cudaMemcpyAsync(dx[static_cast<size_t>(i)], xs[i], xb,
                            cudaMemcpyHostToDevice, st);
        } else {
            cudaMemcpy(dx[static_cast<size_t>(i)], xs[i], xb,
                       cudaMemcpyHostToDevice);
        }

        cudaError_t ei = cudaSuccess;
        const float* dxp = dx[static_cast<size_t>(i)];
        float* dyp = dy[static_cast<size_t>(i)];
        switch (t.type_id) {
            case 19: {
                cuda::GemvIq1sDesc d;
                d.weights = static_cast<const cuda::BlockIQ1S*>(t.device_ptr);
                d.x = dxp;
                d.y = dyp;
                d.n_rows = nr;
                d.n_cols = nc;
                ei = cuda::gemv_iq1s(d, st);
                break;
            }
            case 14:
                ei = cuda::gemv_q6k(
                    static_cast<const cuda::BlockQ6K*>(t.device_ptr), dxp, dyp,
                    nr, nc, st);
                break;
            case 8:
                ei = cuda::gemv_q8_0(
                    static_cast<const cuda::BlockQ8_0G*>(t.device_ptr), dxp,
                    dyp, nr, nc, st);
                break;
            case 13:
                ei = cuda::gemv_q5k(
                    static_cast<const cuda::BlockQ5K*>(t.device_ptr), dxp, dyp,
                    nr, nc, st);
                break;
            case 16:
                ei = cuda::gemv_iq2_xxs(
                    static_cast<const cuda::BlockIQ2XXS*>(t.device_ptr), dxp,
                    dyp, nr, nc, st);
                break;
            case 17:
                ei = cuda::gemv_iq2_xs(
                    static_cast<const cuda::BlockIQ2XS*>(t.device_ptr), dxp,
                    dyp, nr, nc, st);
                break;
            case 22:
                ei = cuda::gemv_iq2_s(
                    static_cast<const cuda::BlockIQ2S*>(t.device_ptr), dxp,
                    dyp, nr, nc, st);
                break;
            case 18:
                ei = cuda::gemv_iq3_xxs(
                    static_cast<const cuda::BlockIQ3XXS*>(t.device_ptr),
                    dxp, dyp, nr, nc, st);
                break;
            default:
                ei = cudaErrorInvalidValue;
                break;
        }
        if (ei != cudaSuccess) {
            // 缓冲留作复用，不 free
            if (error) *error = "gpu_matvec_group: 第 " + std::to_string(i) +
                                " 项 kernel 失败: " + cudaGetErrorString(ei);
            return false;
        }
    }

    // 全部 D2H，最后同步一次
    for (int32_t i = 0; i < n; ++i) {
        const size_t yb = static_cast<size_t>(weights[i]->n_out) * sizeof(float);
        if (st) {
            cudaMemcpyAsync(ys[i], dy[static_cast<size_t>(i)], yb,
                            cudaMemcpyDeviceToHost, st);
        } else {
            cudaMemcpy(ys[i], dy[static_cast<size_t>(i)], yb,
                       cudaMemcpyDeviceToHost);
        }
    }
    if (st) {
        e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) {
            // 缓冲留作复用，不 free
            if (error) *error = std::string("gpu_matvec_group 同步: ") +
                                cudaGetErrorString(e);
            return false;
        }
    }

    // 缓冲留作复用，不 free
    return true;
#else
    (void)error;
    return false;
#endif
}

bool gpu_swiglu_ffn(const GpuTensor& gate, const GpuTensor& up,
                    const GpuTensor& down, const float* x, float* out,
                    int32_t dim, int32_t inter, float limit,
                    std::string* error) {
#ifdef DSV41_WITH_CUDA
    if (!gate.device_ptr || !up.device_ptr || !down.device_ptr) {
        if (error) *error = "gpu_swiglu_ffn: 权重未常驻显存";
        return false;
    }
    if (!x || !out || dim <= 0 || inter <= 0) {
        if (error) *error = "gpu_swiglu_ffn: 参数非法";
        return false;
    }
    if (gate.device != up.device || gate.device != down.device) {
        if (error) *error = "gpu_swiglu_ffn: 三段权重不在同一张卡";
        return false;
    }

    if (set_device_cached(gate.device) != cudaSuccess) {
        if (error) *error = "gpu_swiglu_ffn: cudaSetDevice 失败";
        return false;
    }

    cudaStream_t st = matvec_stream();

    // host 缓冲按需增长
    if (static_cast<int32_t>(g_ffn_host.size()) < inter) {
        g_ffn_host.assign(static_cast<size_t>(inter), 0.0f);
        g_ffn_host2.assign(static_cast<size_t>(inter), 0.0f);
        g_ffn_act.assign(static_cast<size_t>(inter), 0.0f);
    }


    // 从池里取缓冲（复用，不每次 malloc）
    auto* d_x = static_cast<float*>(scratch_get(&g_scratch_x, gate.device,
                                                static_cast<size_t>(dim) * 4));
    auto* d_g = static_cast<float*>(scratch_get(&g_scratch_y, gate.device,
                                                static_cast<size_t>(inter) * 4));
    // up 和 down 各要一块，用两个不同的池槽
    auto* d_u = static_cast<float*>(scratch_get(&g_scratch_z, gate.device,
                                                static_cast<size_t>(inter) * 4));
    auto* d_o = static_cast<float*>(scratch_get(&g_scratch_w, gate.device,
                                                static_cast<size_t>(dim) * 4));
    if (!d_x || !d_g || !d_u || !d_o) {
        if (error) *error = "gpu_swiglu_ffn: 取缓冲失败";
        return false;
    }

    // 1) H2D 输入
    if (st) {
        cudaMemcpyAsync(d_x, x, static_cast<size_t>(dim) * 4,
                        cudaMemcpyHostToDevice, st);
    } else {
        cudaMemcpy(d_x, x, static_cast<size_t>(dim) * 4, cudaMemcpyHostToDevice);
    }

    // 2) gate 与 up：都读 d_x，写不同缓冲
    cudaError_t e = cudaSuccess;
    const int32_t nr_g = static_cast<int32_t>(gate.n_out);
    const int32_t nr_u = static_cast<int32_t>(up.n_out);
    const int32_t nc_g = static_cast<int32_t>(gate.n_in);
    const int32_t nc_u = static_cast<int32_t>(up.n_in);

    auto dispatch = [&](const GpuTensor& t, const float* dx, float* dy,
                        int32_t nr, int32_t nc) -> cudaError_t {
        switch (t.type_id) {
            case 14:
                return cuda::gemv_q6k(
                    static_cast<const cuda::BlockQ6K*>(t.device_ptr), dx, dy, nr,
                    nc, st);
            case 8:
                return cuda::gemv_q8_0(
                    static_cast<const cuda::BlockQ8_0G*>(t.device_ptr), dx, dy,
                    nr, nc, st);
            case 13:
                return cuda::gemv_q5k(
                    static_cast<const cuda::BlockQ5K*>(t.device_ptr), dx, dy, nr,
                    nc, st);
            case 19: {
                cuda::GemvIq1sDesc d;
                d.weights = static_cast<const cuda::BlockIQ1S*>(t.device_ptr);
                d.x = dx;
                d.y = dy;
                d.n_rows = nr;
                d.n_cols = nc;
                return cuda::gemv_iq1s(d, st);
            }
            case 16:
                return cuda::gemv_iq2_xxs(
                    static_cast<const cuda::BlockIQ2XXS*>(t.device_ptr), dx, dy,
                    nr, nc, st);
            case 17:
                return cuda::gemv_iq2_xs(
                    static_cast<const cuda::BlockIQ2XS*>(t.device_ptr), dx, dy,
                    nr, nc, st);
            case 22:
                return cuda::gemv_iq2_s(
                    static_cast<const cuda::BlockIQ2S*>(t.device_ptr), dx, dy,
                    nr, nc, st);
            case 18:
                return cuda::gemv_iq3_xxs(
                    static_cast<const cuda::BlockIQ3XXS*>(t.device_ptr), dx,
                    dy, nr, nc, st);
            case 0:
                return cuda::gemv_f32(static_cast<const float*>(t.device_ptr),
                                      dx, dy, nr, nc, st);
            case 30:
                return cuda::gemv_bf16(
                    static_cast<const uint16_t*>(t.device_ptr), dx, dy, nr, nc,
                    st);
            default:
                return cudaErrorInvalidValue;
        }
    };

    e = dispatch(gate, d_x, d_g, nr_g, nc_g);
    if (e != cudaSuccess) {
        if (error) *error = std::string("gpu_swiglu_ffn: gate ") +
                            cudaGetErrorString(e);
        return false;
    }
    e = dispatch(up, d_x, d_u, nr_u, nc_u);
    if (e != cudaSuccess) {
        if (error) *error = std::string("gpu_swiglu_ffn: up ") +
                            cudaGetErrorString(e);
        return false;
    }

    // 3) 一次把两个结果拷回
    if (st) {
        cudaMemcpyAsync(g_ffn_host.data(), d_g,
                        static_cast<size_t>(inter) * 4,
                        cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(g_ffn_host2.data(), d_u, static_cast<size_t>(inter) * 4,
                        cudaMemcpyDeviceToHost, st);
        e = cudaStreamSynchronize(st);
    } else {
        e = cudaMemcpy(g_ffn_host.data(), d_g, static_cast<size_t>(inter) * 4,
                       cudaMemcpyDeviceToHost);
        e = cudaMemcpy(g_ffn_host2.data(), d_u,
                       static_cast<size_t>(inter) * 4, cudaMemcpyDeviceToHost);
    }
    if (e != cudaSuccess) {
        if (error) *error = std::string("gpu_swiglu_ffn: D2H ") +
                            cudaGetErrorString(e);
        return false;
    }

    // 4) CPU swiglu
    for (int32_t i = 0; i < inter; ++i) {
        float gi = g_ffn_host[static_cast<size_t>(i)];
        float ui = g_ffn_host2[static_cast<size_t>(i)];
        if (gi > limit) gi = limit;
        if (ui > limit) ui = limit;
        if (ui < -limit) ui = -limit;
        const float silu = gi / (1.0f + std::exp(-gi));
        g_ffn_act[static_cast<size_t>(i)] = silu * ui;
    }

    // 5) H2D act，然后 GEMV down
    if (st) {
        cudaMemcpyAsync(d_u, g_ffn_act.data(), static_cast<size_t>(inter) * 4,
                        cudaMemcpyHostToDevice, st);
    } else {
        cudaMemcpy(d_u, g_ffn_act.data(), static_cast<size_t>(inter) * 4,
                   cudaMemcpyHostToDevice);
    }

    e = dispatch(down, d_u, d_o, static_cast<int32_t>(down.n_out),
                 static_cast<int32_t>(down.n_in));
    if (e != cudaSuccess) {
        if (error) *error = std::string("gpu_swiglu_ffn: down ") +
                            cudaGetErrorString(e);
        return false;
    }

    // 6) D2H 输出，最后一次同步
    if (st) {
        cudaMemcpyAsync(out, d_o, static_cast<size_t>(dim) * 4,
                        cudaMemcpyDeviceToHost, st);
        e = cudaStreamSynchronize(st);
    } else {
        e = cudaMemcpy(out, d_o, static_cast<size_t>(dim) * 4,
                       cudaMemcpyDeviceToHost);
    }
    if (e != cudaSuccess) {
        if (error) *error = std::string("gpu_swiglu_ffn: 最后 D2H ") +
                            cudaGetErrorString(e);
        return false;
    }
    return true;
#else
    (void)gate; (void)up; (void)down; (void)x; (void)out;
    (void)dim; (void)inter; (void)limit; (void)error;
    return false;
#endif
}

}  // namespace dsv41
