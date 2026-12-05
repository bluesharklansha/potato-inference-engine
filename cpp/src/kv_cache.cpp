// ============================================================================
// kv_cache.cpp
// ============================================================================
#include "kv_cache.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

#include "fp8.hpp"
#include "ops.hpp"

namespace dsv41 {

namespace {

/// fp16 编解码（只用于 scale）
uint16_t f2h(float f) {
    // float -> half，含 denormal 与舍入。
    //
    // 原实现：
    //   if (exp <= 0) return sign;      // 直接返回 ±0
    // 这会把所有 |f| < 2^-14 = 6.1e-5 的值变成 0，
    // 而 half 的 denormal 能表示到 2^-24 = 5.96e-8。
    //
    // 实测后果（diag_kv_quant）：
    //   kv 块 amax = 1e-3 时 I8 的 scale = amax/127 ≈ 7.9e-6，
    //   f2h 变 0 -> 整块 32 个元素全部解码成 0 -> rel_L2 = 1.0。
    //   真实数据块 amax 是 0.71~11.57 没触发，但是潜伏 bug。
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xFF);
    const uint32_t mant = bits & 0x7FFFFFu;

    // 零 / denormal float
    if (exp32 == 0) return static_cast<uint16_t>(sign);

    // 指数范围：half 的 bias 是 15，float 是 127
    int32_t exp = exp32 - 127 + 15;

    // 溢出 -> inf
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);

    // 正常范围
    if (exp > 0) {
        // 留 3 位给舍入（11 位尾数 vs float 的 23 位）
        uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        // round-to-nearest-even
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
            ++m;
            if (m == 0x400u) {   // 尾数溢出，指数 +1
                m = 0;
                ++exp;
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
    }

    // 需要 denormal：exp <= 0
    //
    // half denormal = m / 2^10 * 2^-14 = m * 2^-24
    // 我们要把 f = 1.mant * 2^(exp32-127) 表示成 m16 * 2^-24
    //   f / 2^-24 = 1.mant * 2^(exp32-127+24)
    //   指数部分 shift = exp32 - 127 + 24 + 15 - 15
    //
    // 更直接：把 (mant | 0x800000) 右移若干位
    const int32_t shift = 1 - exp;   // exp <= 0，所以 shift >= 1
    // 守卫必须是 shift + 13 <= 31（即 shift <= 18）。
    // 原来的 shift > 24 允许 shift 到 24 -> 下面的移位是 37 位 -> UB
    //（32 位移位计数 >= 32，x86 按 mod 32 折叠，掩码和舍入全错）。
    // shift >= 19 时值 < 2^-32，远小于 f16 最小非规格化数 2^-24，刷零即可。
    if (shift > 18) {
        // 太小，舍入到 0
        return static_cast<uint16_t>(sign);
    }
    const uint32_t full = mant | 0x800000u;   // 隐含的 1
    // full 是 24 位，右移 shift 后得到 denormal 的 10 位尾数
    const uint32_t m = full >> (shift + 13);
    // 舍入
    const uint32_t rem_mask = (1u << (shift + 13)) - 1u;
    const uint32_t rem = full & rem_mask;
    const uint32_t half_pt = 1u << (shift + 12);
    uint32_t m2 = m;
    if (rem > half_pt || (rem == half_pt && (m & 1u) != 0u)) ++m2;
    if (m2 >= 0x400u) {
        // 进位到最小正规数
        return static_cast<uint16_t>(sign | 0x0400u);
    }
    return static_cast<uint16_t>(sign | m2);
}

float h2f(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = static_cast<float>(frac) * 5.9604644775390625e-08f;
    } else if (exp == 31) {
        v = frac ? std::nanf("") : INFINITY;
    } else {
        const uint32_t b = ((exp - 15 + 127) << 23) | (frac << 13);
        std::memcpy(&v, &b, 4);
    }
    return sign ? -v : v;
}

}  // namespace

double kv_bytes_per_elem(KvDtype t) {
    switch (t) {
        case KvDtype::F32: return 4.0;
        case KvDtype::I8:  return 1.0 + 2.0 / kKvBlock;
        case KvDtype::I4:  return 0.5 + 2.0 / kKvBlock;
        // E4M3 + UE8M0 block-32：每 32 元素 1 字节 scale + 32 字节值 = 33/32
        case KvDtype::E4M3: return 33.0 / 32.0;
    }
    return 4.0;
}

int64_t LayerKvCache::vec_bytes(KvDtype dt) const {
    const int64_t n = head_dim_;
    switch (dt) {
        case KvDtype::F32: return n * 4;
        case KvDtype::I8:  return n * 1 + (n / kKvBlock) * 2;
        case KvDtype::I4:  return n / 2 + (n / kKvBlock) * 2;
        case KvDtype::E4M3: return n + n / kKvBlock;   // 每块 1 字节 scale
    }
    return n * 4;
}

int64_t LayerKvCache::encode(const float* src, int32_t n, KvDtype dt,
                             uint8_t* dst) {
    if (dt == KvDtype::F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * 4);
        return static_cast<int64_t>(n) * 4;
    }
    if (dt == KvDtype::I8) {
        quantize_i8_blocks(src, reinterpret_cast<int8_t*>(dst), n);
        return static_cast<int64_t>(n) + (n / kKvBlock) * 2;
    }
    if (dt == KvDtype::E4M3) {
        // 官方 V4.1 的 SWA KV：
        //   e4m3 blocks of 32 with UE8M0 scales
        //   （reference repo patches/sglang-tier0/11-v41-kv-layout.patch）
        //
        // 布局：每 32 个元素 = [1 字节 ue8m0 scale][32 字节 e4m3]
        //
        // 为什么不能逐元素直接转：e4m3 范围只有 ±448，
        // 而 kv 的 rms 约 0.25~2、max 可到 11，直接转会丢精度。
        const int32_t nb = n / kKvBlock;
        int64_t off = 0;
        for (int32_t b = 0; b < nb; ++b) {
            const float* xb = src + static_cast<int64_t>(b) * kKvBlock;

            float amax = 0.0f;
            for (int32_t i = 0; i < kKvBlock; ++i) {
                const float v = std::fabs(xb[i]);
                if (v > amax) amax = v;
            }
            // 与 kernel.py / act_quant 一致：下界 1e-4
            if (amax < 1e-4f) amax = 1e-4f;

            // scale = 2^ceil(log2(amax / 448))，2 的幂（UE8M0 只能表示 2 的幂）
            const float s_raw = amax * (1.0f / kE4M3Max);
            float sc = std::exp2(std::ceil(std::log2(s_raw)));

            // scale 字节（e8m0：只存指数）
            dst[off++] = f32_to_e8m0(sc);
            // 用存回去的值（可能被 e8m0 舍入）
            sc = e8m0_to_f32(dst[off - 1]);
            if (sc == 0.0f) sc = 1.0f;
            const float inv = 1.0f / sc;

            uint8_t* qb = dst + off;
            for (int32_t i = 0; i < kKvBlock; ++i) {
                float q = xb[i] * inv;
                if (q > kE4M3Max) q = kE4M3Max;
                if (q < -kE4M3Max) q = -kE4M3Max;
                qb[i] = f32_to_e4m3(q);
            }
            off += kKvBlock;
        }
        return off;
    }
    quantize_i4_blocks(src, dst, n);
    return static_cast<int64_t>(n) / 2 + (n / kKvBlock) * 2;
}

bool LayerKvCache::decode(const uint8_t* src, int32_t n, KvDtype dt,
                          float* dst) {
    if (dt == KvDtype::F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * 4);
        return true;
    }
    if (dt == KvDtype::I8) {
        dequantize_i8_blocks(reinterpret_cast<const int8_t*>(src), dst, n);
        return true;
    }
    if (dt == KvDtype::E4M3) {
        // 与 encode 对称：每 32 元素 = [1 字节 ue8m0 scale][32 字节 e4m3]
        const int32_t nb = n / kKvBlock;
        int64_t off = 0;
        for (int32_t b = 0; b < nb; ++b) {
            float sc = e8m0_to_f32(src[off++]);
            if (sc == 0.0f) sc = 1.0f;
            const uint8_t* qb = src + off;
            float* yb = dst + static_cast<int64_t>(b) * kKvBlock;
            for (int32_t i = 0; i < kKvBlock; ++i) {
                yb[i] = e4m3_to_f32(qb[i]) * sc;
            }
            off += kKvBlock;
        }
        return true;
    }
    dequantize_i4_blocks(src, dst, n);
    return true;
}

bool LayerKvCache::init(int32_t window_size, int32_t head_dim,
                        int32_t compress_ratio, int64_t max_positions,
                        KvDtype dtype, std::string* error) {
    if (window_size <= 0 || head_dim <= 0) {
        if (error) *error = "window_size / head_dim 必须为正";
        return false;
    }
    if (head_dim % kKvBlock != 0) {
        if (error) {
            *error = "head_dim 必须是 " + std::to_string(kKvBlock) +
                     " 的整数倍，实际 " + std::to_string(head_dim);
        }
        return false;
    }
    if (compress_ratio < 0) {
        if (error) *error = "compress_ratio 不能为负";
        return false;
    }

    window_size_ = window_size;
    head_dim_ = head_dim;
    compress_ratio_ = compress_ratio;
    max_positions_ = (compress_ratio > 0)
                         ? std::max<int64_t>(0, max_positions) : 0;
    filled_ = 0;
    dtype_ = dtype;

    window_.assign(static_cast<size_t>(window_size_) * vec_bytes(dtype_), 0);
    if (compress_ratio_ > 0) {
        compress_.assign(static_cast<size_t>(max_positions_) * vec_bytes(dtype_),
                         0);
    } else {
        compress_.clear();
    }
    return true;
}

bool LayerKvCache::write_window(int64_t pos, const float* kv) {
    if (!ready() || !kv || pos < 0) return false;
    const int32_t slot = static_cast<int32_t>(pos % window_size_);
    const int64_t vb = vec_bytes(dtype_);
    uint8_t* dst = window_.data() + static_cast<int64_t>(slot) * vb;
    encode(kv, head_dim_, dtype_, dst);
    return true;
}

bool LayerKvCache::read_window(int32_t slot, float* out) const {
    if (!ready() || !out) return false;
    if (slot < 0 || slot >= window_size_) return false;
    const int64_t vb = vec_bytes(dtype_);
    const uint8_t* src = window_.data() + static_cast<int64_t>(slot) * vb;
    return decode(src, head_dim_, dtype_, out);
}

bool LayerKvCache::save_window(std::vector<uint8_t>* dst) const {
    if (!ready() || dst == nullptr) return false;
    dst->assign(window_.begin(), window_.end());
    return true;
}

bool LayerKvCache::restore_window(const std::vector<uint8_t>& src) {
    if (!ready()) return false;
    if (src.size() != window_.size()) return false;
    std::memcpy(window_.data(), src.data(), window_.size());
    return true;
}

bool LayerKvCache::const_cast_write_compress(int64_t group,
                                            const float* latent) const {
    // 转发用的入口：const 指针不能让调用方改，但写入本身是写源层。
    // 语义上等价于「源层是共享可变状态」。
    return const_cast<LayerKvCache*>(this)->write_compress(group, latent);
}

bool LayerKvCache::write_compress(int64_t group, const float* latent) {
    // 压缩缓存是跨层共享的：非 source 层转发给 source 层。
    //
    // 官方所有 ratio>0 层都读 shared_attn.compress_kv，但只有 kv_source 层
    // （本模型 2/8/14/20）真正写入。我们的实现每层独立缓存，
    // 所以必须显式转发，否则非 source 层会写到自己那张表里、
    // 而读到的是另一张（全零的）表。
    if (compress_src_ != nullptr) {
        return compress_src_->const_cast_write_compress(group, latent);
    }
    if (!ready() || !latent || compress_ratio_ <= 0) return false;
    if (group < 0 || group >= max_positions_) return false;
    const int64_t vb = vec_bytes(dtype_);
    uint8_t* dst = compress_.data() + group * vb;
    encode(latent, head_dim_, dtype_, dst);
    if (group + 1 > filled_) filled_ = group + 1;
    return true;
}

bool LayerKvCache::read_compress(int64_t group, float* out) const {
    // 同 write：转发给 source 层
    if (compress_src_ != nullptr) {
        return compress_src_->read_compress(group, out);
    }
    if (!ready() || !out || compress_ratio_ <= 0) return false;
    if (group < 0 || group >= filled_) return false;
    const int64_t vb = vec_bytes(dtype_);
    const uint8_t* src = compress_.data() + group * vb;
    return decode(src, head_dim_, dtype_, out);
}

bool LayerKvCache::set_dtype(KvDtype t) {
    if (!ready()) return false;
    if (t == dtype_) return true;

    // 先把现有数据解到 fp32，再按新精度重编码
    const int64_t old_vb = vec_bytes(dtype_);
    std::vector<float> buf(static_cast<size_t>(head_dim_));

    std::vector<uint8_t> new_window(
        static_cast<size_t>(window_size_) * vec_bytes(t), 0);
    for (int32_t s = 0; s < window_size_; ++s) {
        const uint8_t* src = window_.data() + static_cast<int64_t>(s) * old_vb;
        decode(src, head_dim_, dtype_, buf.data());
        encode(buf.data(), head_dim_, t,
               new_window.data() + static_cast<int64_t>(s) * vec_bytes(t));
    }

    std::vector<uint8_t> new_compress;
    if (compress_ratio_ > 0) {
        new_compress.assign(
            static_cast<size_t>(max_positions_) * vec_bytes(t), 0);
        for (int64_t g = 0; g < filled_; ++g) {
            const uint8_t* src = compress_.data() + g * old_vb;
            decode(src, head_dim_, dtype_, buf.data());
            encode(buf.data(), head_dim_, t,
                   new_compress.data() + g * vec_bytes(t));
        }
    }

    window_.swap(new_window);
    if (compress_ratio_ > 0) compress_.swap(new_compress);
    dtype_ = t;
    return true;
}

void LayerKvCache::clear() {
    window_.clear();
    compress_.clear();
    filled_ = 0;
    window_size_ = 0;
    head_dim_ = 0;
    max_positions_ = 0;
}

int64_t LayerKvCache::bytes() const {
    return static_cast<int64_t>(window_.size() + compress_.size());
}

std::string LayerKvCache::describe() const {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    const char* dt = (dtype_ == KvDtype::F32) ? "fp32"
                     : (dtype_ == KvDtype::I8) ? "int8"
                     : (dtype_ == KvDtype::I4) ? "int4" : "e4m3";
    os << "KV 缓存 window=" << window_size_
       << " head_dim=" << head_dim_
       << " ratio=" << compress_ratio_
       << " dtype=" << dt
       << " 占用 " << static_cast<double>(bytes()) / (1024.0 * 1024.0)
       << " MiB";
    if (compress_ratio_ > 0) {
        os << " 压缩 " << filled_ << "/" << max_positions_;
    }
    return os.str();
}

}  // namespace dsv41
