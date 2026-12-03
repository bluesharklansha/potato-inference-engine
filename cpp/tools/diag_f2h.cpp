// diag_f2h.cpp -- 验证 fp16 转换（含 denormal）
//
// 测 f2h -> h2f 的往返误差，覆盖：
//   正常范围、denormal 范围、下溢、溢出、零、负数
//
// 判据：
//   - 正常范围内相对误差应 <= 2^-11（half 的精度）
//   - denormal 范围（|x| < 6.1e-5）能表示，不被归零
//   - 极小值（|x| < 3e-8）舍入到 0 是正常的
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace dsv41_detail {
// 从 kv_cache.cpp 复制的实现（那里是匿名命名空间，外部拿不到）
uint16_t f2h(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xFF);
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp32 == 0) return static_cast<uint16_t>(sign);

    int32_t exp = exp32 - 127 + 15;

    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);

    if (exp > 0) {
        uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
            ++m;
            if (m == 0x400u) {
                m = 0;
                ++exp;
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign |
                                     (static_cast<uint32_t>(exp) << 10) | m);
    }

    const int32_t shift = 1 - exp;
    if (shift > 18) return static_cast<uint16_t>(sign);   // shift+13 <= 31
    const uint32_t full = mant | 0x800000u;
    const uint32_t m = full >> (shift + 13);
    const uint32_t rem_mask = (1u << (shift + 13)) - 1u;
    const uint32_t rem = full & rem_mask;
    const uint32_t half_pt = 1u << (shift + 12);
    uint32_t m2 = m;
    if (rem > half_pt || (rem == half_pt && (m & 1u) != 0u)) ++m2;
    if (m2 >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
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
}  // namespace dsv41_detail

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    using dsv41_detail::f2h;
    using dsv41_detail::h2f;

    std::printf("%-14s %-14s %-14s %-12s %s\n", "input", "half", "back", "rel_err",
                "verdict");
    std::printf("%s\n", std::string(72, '-').c_str());

    const float cases[] = {
        // 正常范围
        1.0f, 0.5f, 100.0f, 448.0f, 65504.0f,
        // 小值（原来会归零）
        6.1e-5f, 3.0e-5f, 1.0e-5f, 7.9e-6f, 1.0e-6f, 1.0e-7f,
        // 极小
        1.0e-8f, 1.0e-9f,
        // 零和负数
        0.0f, -1.0f, -7.9e-6f,
        // 溢出
        70000.0f,
    };

    int bad = 0;
    for (float x : cases) {
        const uint16_t h = f2h(x);
        const float back = h2f(h);
        const double rel =
            (std::fabs(x) > 1e-30) ? std::fabs(back - x) / std::fabs(x) : 0.0;
        const char* verdict = "";
        if (std::fabs(x) >= 6.1e-5f) {
            // 正常范围：误差应 <= 2^-11 = 4.9e-4
            if (rel > 5e-4 && std::fabs(x) < 65000.0f) {
                verdict = "BAD (正常范围精度不足)";
                ++bad;
            } else {
                verdict = "ok";
            }
        } else if (std::fabs(x) >= 3.0e-8f) {
            // denormal 范围：应能表示（不为 0）
            if (back == 0.0f) {
                verdict = "BAD (被归零)";
                ++bad;
            } else {
                verdict = "ok (denormal)";
            }
        } else {
            // 太小，归零可接受
            verdict = back == 0.0f ? "ok (下溢到 0)" : "ok";
        }
        std::printf("%-14.4e %-14u %-14.4e %-12.3e %s\n", x, (unsigned)h, back,
                    rel, verdict);
    }

    // 舍入正确性：half 只有 11 位尾数，检查 round-to-nearest-even
    std::printf("\n=== 舍入检查（0.1 的连续倍数）===\n");
    for (int k = 1; k <= 5; ++k) {
        const float x = 0.1f * static_cast<float>(k);
        const uint16_t h = f2h(x);
        const float back = h2f(h);
        std::printf("  %.6f -> half %u -> %.6f  (rel %.3e)\n", x, (unsigned)h,
                    back, std::fabs(back - x) / x);
    }

    std::printf("\n%s\n", bad == 0 ? "全部通过" : "有失败项");
    return bad;
}
