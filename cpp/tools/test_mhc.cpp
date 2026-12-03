// ============================================================================
// test_mhc.cpp —— Hyper-Connections 自检
//
// 期望值由 mhc_ref.py 生成（纯 Python 复刻官方 kernel.py:413-465），
// 不是我自己算的，也不是把 C++ 的输出抄回来。
// ============================================================================
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "mhc.hpp"

using namespace dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const std::string& what) {
    if (cond) ++g_pass;
    else { ++g_fail; std::printf("  FAIL: %s\n", what.c_str()); }
}

bool near(float a, float b, float tol = 1e-6f) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

// ==== 由 mhc_ref.py 生成，勿手改 ====
static const float kMixes[24] = {
    -0.123800796f, 0.071524963f, 0.383369194f, -0.749997061f,
    -0.444354473f, 0.482754624f, -0.543558878f, -0.239318181f,
    0.756643684f, 0.749704938f, -0.572500850f, -0.235363182f,
    -0.884459987f, -0.307302294f, 0.422468526f, -0.113964474f,
    1.021489268f, -0.137921997f, -0.566113617f, -0.014000945f,
    -0.125770495f, -0.636830571f, -0.118709670f, 0.183064277f
};
static const float kHcScale[3] = {0.500000000f, 0.750000000f, 1.250000000f};
static const float kHcBase[24] = {
    -0.139588969f, 0.221437197f, 0.163742273f, -0.021942589f,
    0.237321153f, 0.005152093f, 0.118109104f, -0.124565011f,
    0.019786157f, 0.041286827f, -0.178900038f, 0.106511765f,
    -0.144072744f, -0.076963133f, 0.013271103f, 0.121052572f,
    -0.047116058f, -0.180611447f, 0.025542056f, -0.068080391f,
    0.048814548f, -0.049937684f, 0.040769922f, -0.120562297f
};

static const float kExpectPre[4] = {
    0.449798387f, 0.563948787f, 0.587933959f, 0.402048490f
};
static const float kExpectPost[4] = {
    0.952064416f, 1.181573186f, 0.856223153f, 0.849133672f
};
static const float kExpectComb[16] = {
    0.283296501f, 0.494805334f, 0.075141072f, 0.146756093f,
    0.048506451f, 0.184028348f, 0.495549585f, 0.271914616f,
    0.488616204f, 0.173065007f, 0.123065633f, 0.215252155f,
    0.179579844f, 0.148100310f, 0.306242711f, 0.366076135f
};

// ==== hc_pre / hc_post 参考 ====
static constexpr int32_t kDim = 8;
static const float kPreX[32] = {
    0.140638268f, 1.077007305f, -0.537785147f, 0.582886688f,
    -0.860761830f, 1.431885129f, 1.950884008f, -1.029880265f,
    -0.714649168f, -0.690311904f, -0.765325238f, 3.063193193f,
    1.385343769f, -0.660203263f, 0.356903836f, -0.302187524f,
    -0.145707384f, -2.324198251f, 1.435788825f, 0.011076021f,
    -0.697821981f, 1.126676531f, 1.157866275f, 0.923555528f,
    0.295526556f, 1.141731663f, 0.731864870f, -1.708377699f,
    -0.225257112f, -0.136602232f, -1.012150745f, -0.833374460f
};
static const float kPreW[4] = {0.3f, 0.5f, 0.7f, 0.9f};
static const float kExpectPreOut[8] = {
    -0.151154372f, -0.621434040f, 1.119732397f, 0.176675889f,
    -0.256763453f, 0.765195470f, 0.663287842f, -0.563605986f
};
static const float kPostSub[8] = {
    -0.667470942f, -0.965308942f, -0.838102699f, 0.562023013f,
    -0.831908875f, 1.255017472f, -0.651663796f, -0.676380916f
};
static const float kPostResid[32] = {
    1.115501461f, 0.580321771f, -0.269227947f, 1.705899711f,
    -1.260419839f, 0.030273122f, 0.529614121f, 0.936024065f,
    0.255683382f, 1.263680369f, 0.531873409f, 0.330340766f,
    1.578179317f, -0.496761755f, -2.031694702f, -0.470213218f,
    0.775988131f, -0.359944659f, 3.078436450f, -0.264530564f,
    1.349353723f, 1.330611534f, 2.673962738f, 0.577048652f,
    -0.671055790f, -0.405740343f, -0.015710708f, 0.145798999f,
    -0.573113848f, -1.710062854f, -0.618278829f, -0.769468278f
};
static const float kPostW[4] = {1.1f, 0.9f, 1.3f, 0.7f};
static const float kExpectPostOut[32] = {
    -0.331859821f, -0.358752417f, -0.505999133f, 1.266474888f,
    -0.473996812f, 0.992316555f, -1.461897485f, -0.781074779f,
    -0.297491121f, -0.896772843f, 0.851773996f, 0.557916786f,
    -0.006593103f, 1.233958830f, 0.222264939f, -0.573145633f,
    -0.327359023f, -0.884281452f, -0.753566004f, 1.620159513f,
    -1.381520402f, 1.356000410f, -0.744013085f, -0.597930967f,
    -0.237058094f, -0.643112996f, 0.380748222f, 0.721047860f,
    -0.371526925f, 0.591854985f, -0.069406779f, -0.479981339f
};

// ---- split_sinkhorn ----
void test_split_sinkhorn() {
    MhcConfig cfg;   // hc_mult=4, iters=20, eps=1e-6
    MhcCoeffs c;
    split_sinkhorn(kMixes, kHcScale, kHcBase, cfg, &c);

    check(c.pre.size() == 4, "pre 长度应为 4");
    check(c.post.size() == 4, "post 长度应为 4");
    check(c.comb.size() == 16, "comb 长度应为 16");

    for (int i = 0; i < 4; ++i) {
        check(near(c.pre[static_cast<size_t>(i)], kExpectPre[i]),
              "pre[" + std::to_string(i) + "] = " +
                  std::to_string(c.pre[static_cast<size_t>(i)]) +
                  " 期望 " + std::to_string(kExpectPre[i]));
        check(near(c.post[static_cast<size_t>(i)], kExpectPost[i]),
              "post[" + std::to_string(i) + "] = " +
                  std::to_string(c.post[static_cast<size_t>(i)]) +
                  " 期望 " + std::to_string(kExpectPost[i]));
    }
    for (int i = 0; i < 16; ++i) {
        check(near(c.comb[static_cast<size_t>(i)], kExpectComb[i], 2e-6f),
              "comb[" + std::to_string(i) + "] = " +
                  std::to_string(c.comb[static_cast<size_t>(i)]) +
                  " 期望 " + std::to_string(kExpectComb[i]));
    }

    // pre 应落在 (eps, 1+eps) 区间：sigmoid + eps
    for (float v : c.pre) {
        check(v > 1e-6f && v <= 1.0f + 1e-5f,
              "pre 应落在 (eps, 1+eps]，实际 " + std::to_string(v));
    }
    // post 应落在 (0, 2)：2*sigmoid
    for (float v : c.post) {
        check(v > 0.0f && v < 2.0f + 1e-5f,
              "post 应落在 (0,2)，实际 " + std::to_string(v));
    }

    // comb 双随机性：行和与列和都应接近 1-eps（每步加 eps 导致略小于 1）
    for (int j = 0; j < 4; ++j) {
        double rs = 0;
        for (int k = 0; k < 4; ++k)
            rs += c.comb[static_cast<size_t>(j * 4 + k)];
        check(std::fabs(rs - 1.0) < 1e-4,
              "comb 行 " + std::to_string(j) + " 和应接近 1，实际 " +
                  std::to_string(rs));
    }
    for (int k = 0; k < 4; ++k) {
        double cs = 0;
        for (int j = 0; j < 4; ++j)
            cs += c.comb[static_cast<size_t>(j * 4 + k)];
        check(std::fabs(cs - 1.0) < 1e-4,
              "comb 列 " + std::to_string(k) + " 和应接近 1，实际 " +
                  std::to_string(cs));
    }
}

// ---- compute_mixes ----
void test_compute_mixes() {
    // 用单位矩阵验证：mixes = x * rsqrt(mean(x^2)+eps)
    const int32_t hc = 4;
    const int32_t dim = 4;
    const int32_t stream = hc * dim;
    const int32_t mix_size = (2 + hc) * hc;

    std::vector<float> x(static_cast<size_t>(stream));
    for (int32_t i = 0; i < stream; ++i)
        x[static_cast<size_t>(i)] = static_cast<float>(i + 1);

    // hc_fn 形状 (stream, mix_size) = (in, out)，与实测 GGUF 一致。
    // 元素 (in=i, out=o) 在 fn[i + o*stream]。
    // 构造「前 min(stream,mix_size) 个单位行」：fn[i + i*stream] = 1
    std::vector<float> fn(static_cast<size_t>(mix_size) * stream, 0.0f);
    for (int32_t i = 0; i < stream && i < mix_size; ++i)
        fn[static_cast<size_t>(i) + static_cast<size_t>(i) * stream] = 1.0f;

    std::vector<float> out(static_cast<size_t>(mix_size), 0.0f);
    compute_mixes(x.data(), hc, dim, fn.data(), 1e-20f, out.data());

    // 手算 rsqrt
    double ss = 0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const float rsqrt = static_cast<float>(1.0 / std::sqrt(ss / stream + 1e-20));

    bool ok = true;
    for (int32_t i = 0; i < stream; ++i) {
        const float want = x[static_cast<size_t>(i)] * rsqrt;
        if (!near(out[static_cast<size_t>(i)], want, 1e-5f)) ok = false;
    }
    check(ok, "compute_mixes 单位矩阵情形不符");

    // 其余行（hc_fn 为 0）应输出 0
    bool rest_zero = true;
    for (int32_t i = stream; i < mix_size; ++i)
        if (std::fabs(out[static_cast<size_t>(i)]) > 1e-9f) rest_zero = false;
    check(rest_zero, "compute_mixes 零行应输出 0");
}

// ---- 验证 hc_fn 的 (in, out) 布局方向 ----
void test_hc_fn_layout() {
    // 构造一个只有 (in=0, out=1) 为非零的矩阵。
    // 若布局正确，mixes[1] 应等于 x[0]*rsqrt，其余为 0。
    // 若把 in/out 搞反（旧 bug），会命中错误的元素，结果完全不同。
    const int32_t hc = 4;
    const int32_t dim = 2;
    const int32_t stream = hc * dim;          // 8
    const int32_t mix_size = (2 + hc) * hc;   // 24

    std::vector<float> x(static_cast<size_t>(stream));
    for (int32_t i = 0; i < stream; ++i)
        x[static_cast<size_t>(i)] = static_cast<float>(i + 1);

    std::vector<float> fn(static_cast<size_t>(stream) * mix_size, 0.0f);
    // (in=0, out=1) 设为 1
    fn[0 + 1 * static_cast<size_t>(stream)] = 1.0f;

    std::vector<float> out(static_cast<size_t>(mix_size), 0.0f);
    compute_mixes(x.data(), hc, dim, fn.data(), 1e-20f, out.data());

    // rsqrt = 1/sqrt(mean(x^2))
    double ss = 0; for (float v : x) ss += double(v) * v;
    const float rsqrt = static_cast<float>(1.0 / std::sqrt(ss / stream + 1e-20));

    check(near(out[1], x[0] * rsqrt, 1e-5f),
          "mixes[1] 应等于 x[0]*rsqrt（验证 (in,out) 布局），实际 " +
              std::to_string(out[1]) + " 期望 " +
              std::to_string(x[0] * rsqrt));

    bool others_zero = true;
    for (int32_t o = 0; o < mix_size; ++o) {
        if (o == 1) continue;
        if (std::fabs(out[static_cast<size_t>(o)]) > 1e-9f) others_zero = false;
    }
    check(others_zero, "其余 mixes 应为 0");
}

// ---- hc_pre ----
void test_hc_pre() {
    std::vector<float> out(kDim, 0.0f);
    hc_pre(kPreX, 4, kDim, kPreW, out.data());
    for (int32_t i = 0; i < kDim; ++i) {
        check(near(out[static_cast<size_t>(i)], kExpectPreOut[i], 1e-5f),
              "hc_pre[" + std::to_string(i) + "] = " +
                  std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kExpectPreOut[i]));
    }
}

// ---- hc_post ----
void test_hc_post() {
    // 复用 split_sinkhorn 得到的 comb
    MhcConfig cfg;
    MhcCoeffs c;
    split_sinkhorn(kMixes, kHcScale, kHcBase, cfg, &c);

    std::vector<float> out(static_cast<size_t>(4 * kDim), 0.0f);
    hc_post(kPostSub, kPostResid, 4, kDim, kPostW, c.comb.data(), out.data());

    for (int32_t i = 0; i < 4 * kDim; ++i) {
        check(near(out[static_cast<size_t>(i)], kExpectPostOut[i], 1e-5f),
              "hc_post[" + std::to_string(i) + "] = " +
                  std::to_string(out[static_cast<size_t>(i)]) + " 期望 " +
                  std::to_string(kExpectPostOut[i]));
    }
}

// ---- 边界 ----
void test_edges() {
    // sinkhorn_iters=1：只做 softmax+eps 和一次列归一
    {
        MhcConfig cfg;
        cfg.sinkhorn_iters = 1;
        MhcCoeffs c;
        split_sinkhorn(kMixes, kHcScale, kHcBase, cfg, &c);
        check(c.comb.size() == 16, "iters=1 时 comb 仍应有 16 项");

        bool finite = true;
        for (float v : c.comb) if (!std::isfinite(v)) finite = false;
        check(finite, "iters=1 时 comb 出现非有限值");
    }

    // 极大输入不应溢出
    {
        std::vector<float> big(24, 100.0f);
        std::vector<float> base(24, 0.0f);
        MhcConfig cfg;
        MhcCoeffs c;
        split_sinkhorn(big.data(), kHcScale, base.data(), cfg, &c);
        bool finite = true;
        for (float v : c.pre) if (!std::isfinite(v)) finite = false;
        for (float v : c.post) if (!std::isfinite(v)) finite = false;
        for (float v : c.comb) if (!std::isfinite(v)) finite = false;
        check(finite, "极大输入导致非有限值");
    }

    // hc_mult=2 的小情形不应崩
    {
        MhcConfig cfg;
        cfg.hc_mult = 2;
        const int32_t ms = (2 + 2) * 2;
        std::vector<float> mix(static_cast<size_t>(ms), 0.1f);
        std::vector<float> base(static_cast<size_t>(ms), 0.0f);
        MhcCoeffs c;
        split_sinkhorn(mix.data(), kHcScale, base.data(), cfg, &c);
        check(c.comb.size() == 4, "hc_mult=2 时 comb 应为 4 项");
    }
}

}  // namespace

int main() {
    std::printf("=== Hyper-Connections (mHC) 自检 ===\n\n");

    std::printf("[split_sinkhorn]\n");  test_split_sinkhorn();
    std::printf("[compute_mixes]\n");   test_compute_mixes();
    std::printf("[hc_fn layout]\n");    test_hc_fn_layout();
    std::printf("[hc_pre]\n");          test_hc_pre();
    std::printf("[hc_post]\n");         test_hc_post();
    std::printf("[edges]\n");           test_edges();

    std::printf("\n=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
