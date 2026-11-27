// ============================================================================
// sampling.cpp
// ============================================================================
#include "sampling.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace dsv41 {

int32_t argmax(const float* logits, int32_t n) {
    if (n <= 0) return 0;
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

int32_t sample(const float* logits, int32_t n_vocab, const SampleConfig& cfg,
               Rng& rng, const int32_t* recent_ids, int32_t n_recent) {
    if (n_vocab <= 0) return 0;

    std::vector<float> buf(logits, logits + n_vocab);

    // ---- repetition penalty ----
    // 只惩罚最近出现过的 token，除以/乘以 penalty（正负分开处理）
    if (cfg.repetition_penalty > 1.0f && recent_ids && n_recent > 0) {
        for (int32_t i = 0; i < n_recent; ++i) {
            const int32_t id = recent_ids[i];
            if (id < 0 || id >= n_vocab) continue;
            float& v = buf[static_cast<size_t>(id)];
            if (v > 0.0f) v /= cfg.repetition_penalty;
            else v *= cfg.repetition_penalty;
        }
    }

    // ---- temperature ----
    if (cfg.temperature <= 0.0f) {
        // temp=0 即贪心
        return argmax(buf.data(), n_vocab);
    }
    {
        const float inv = 1.0f / cfg.temperature;
        for (float& v : buf) v *= inv;
    }

    // ---- top_k ----
    std::vector<int32_t> order;
    if (cfg.top_k > 0 && cfg.top_k < n_vocab) {
        order.resize(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i)
            order[static_cast<size_t>(i)] = i;
        std::partial_sort(order.begin(),
                          order.begin() + cfg.top_k, order.end(),
                          [&](int32_t a, int32_t b) {
                              return buf[static_cast<size_t>(a)] >
                                     buf[static_cast<size_t>(b)];
                          });
        order.resize(static_cast<size_t>(cfg.top_k));
        // 其余置 -inf
        std::vector<char> keep(static_cast<size_t>(n_vocab), 0);
        for (int32_t id : order) keep[static_cast<size_t>(id)] = 1;
        for (int32_t i = 0; i < n_vocab; ++i)
            if (!keep[static_cast<size_t>(i)]) buf[static_cast<size_t>(i)] = -INFINITY;
    }

    // ---- softmax ----
    float mx = -INFINITY;
    for (float v : buf) mx = std::max(mx, v);
    if (!std::isfinite(mx)) {
        // 全 -inf：退化为 argmax（用原 logits）
        return argmax(logits, n_vocab);
    }
    double sum = 0.0;
    for (float& v : buf) {
        if (v == -INFINITY) continue;
        v = std::exp(v - mx);
        sum += v;
    }
    if (sum <= 0.0) return argmax(logits, n_vocab);
    {
        const float inv = static_cast<float>(1.0 / sum);
        for (float& v : buf) if (v != -INFINITY) v *= inv;
    }

    // ---- top_p（nucleus）----
    // 只保留累积概率达到 top_p 的最小集合
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        std::vector<int32_t> idx(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i)
            idx[static_cast<size_t>(i)] = i;
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            return buf[static_cast<size_t>(a)] > buf[static_cast<size_t>(b)];
        });

        double acc = 0.0;
        size_t cut = idx.size();
        for (size_t i = 0; i < idx.size(); ++i) {
            acc += buf[static_cast<size_t>(idx[i])];
            if (acc >= cfg.top_p) { cut = i + 1; break; }
        }
        std::vector<char> keep(static_cast<size_t>(n_vocab), 0);
        for (size_t i = 0; i < cut; ++i) keep[static_cast<size_t>(idx[i])] = 1;

        double new_sum = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (keep[static_cast<size_t>(i)]) {
                if (buf[static_cast<size_t>(i)] != -INFINITY)
                    new_sum += buf[static_cast<size_t>(i)];
            } else {
                buf[static_cast<size_t>(i)] = 0.0f;
            }
        }
        if (new_sum > 0.0) {
            const float inv = static_cast<float>(1.0 / new_sum);
            for (float& v : buf) v *= inv;
        }
    }

    // ---- 抽样 ----
    const float u = rng.next_float();
    double acc = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float p = buf[static_cast<size_t>(i)];
        if (p <= 0.0f) continue;
        acc += p;
        if (static_cast<float>(acc) >= u) return i;
    }
    // 浮点累加误差兜底：返回最后一个正概率 token
    for (int32_t i = n_vocab - 1; i >= 0; --i) {
        if (buf[static_cast<size_t>(i)] > 0.0f) return i;
    }
    return argmax(logits, n_vocab);
}

}  // namespace dsv41
