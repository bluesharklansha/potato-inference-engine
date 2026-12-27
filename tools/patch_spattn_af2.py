import io

P = r'F:\DSH工作区\推理引擎\cpp\src\attention_forward.cpp'
s = io.open(P, encoding='utf-8', errors='ignore').read().replace('\r\n', '\n')

if 'attn_parallel' in s:
    print('已改过'); raise SystemExit(0)

for inc in ('#include <thread>', '#include <vector>', '#include <cstdlib>'):
    if inc not in s:
        i = s.find('#include ')
        s = s[:i] + inc + '\n' + s[i:]

HELPER = '''namespace {

/// 稀疏 attention 的线程数（DSV41_ATTN_THREADS 可覆盖）。
int attn_threads() {
    static const int k = [] {
        const char* v = std::getenv("DSV41_ATTN_THREADS");
        int n = (v != nullptr) ? std::atoi(v) : 0;
        if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
        if (n > 32) n = 32;
        if (n < 1) n = 1;
        return n;
    }();
    return k;
}

template <typename Fn>
void attn_parallel(int64_t n, Fn&& fn) {
    const int nt = attn_threads();
    if (nt <= 1 || n < 64) { fn(int64_t(0), n); return; }
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(nt - 1));
    for (int i = 1; i < nt; ++i) {
        const int64_t a = n * i / nt, b = n * (i + 1) / nt;
        th.emplace_back([&fn, a, b]() { fn(a, b); });
    }
    fn(int64_t(0), n / nt);
    for (auto& t : th) t.join();
}

}  // namespace

'''

NEW = '''void sparse_attn_batch(const float* q, const float* kv, const float* attn_sink,
                       const int32_t* idx, int32_t idx_stride, int32_t n_q,
                       int32_t n_kv, int32_t n_heads, int32_t head_dim,
                       int32_t width, float softmax_scale, float* out,
                       float* smax_all, float* ssum_all) {
    constexpr float kNegHuge = -1e30f;
    const int64_t q_stride = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t total = static_cast<int64_t>(n_q) * n_heads;

    // 并行：(query, head) 两两独立，按 (m,h) 分块。
    // 每个 (m,h) 内部仍是 t 递增 / d 递增的原次序 -> 与串行版逐位相同。
    attn_parallel(total, [&](int64_t b0, int64_t b1) {
        for (int64_t ji = b0; ji < b1; ++ji) {
            const int32_t m = static_cast<int32_t>(ji / n_heads);
            const int32_t h = static_cast<int32_t>(ji % n_heads);
            const float* qh = q + static_cast<int64_t>(m) * q_stride +
                              static_cast<int64_t>(h) * head_dim;
            float* oh = out + static_cast<int64_t>(m) * q_stride +
                        static_cast<int64_t>(h) * head_dim;
            const int32_t* row = idx + static_cast<int64_t>(m) * idx_stride;

            float smax = kNegHuge;
            float ssum = 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;

            for (int32_t t = 0; t < width; ++t) {
                const int32_t kvi = row[t];
                if (kvi < 0 || kvi >= n_kv) continue;
                const float* kvt = kv + static_cast<int64_t>(kvi) * head_dim;

                float acc = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    acc += qh[d] * kvt[d];
                }
                const float sv = acc * softmax_scale;

                const float new_max = std::max(smax, sv);
                const float sc = std::exp(smax - new_max);
                const float w = std::exp(sv - new_max);
                ssum = ssum * sc + w;
                for (int32_t d = 0; d < head_dim; ++d) {
                    oh[d] = oh[d] * sc + w * kvt[d];
                }
                smax = new_max;
            }

            const float sink = attn_sink ? attn_sink[h] : kNegHuge;
            ssum += std::exp(sink - smax);

            if (ssum > 0.0f) {
                const float inv = 1.0f / ssum;
                for (int32_t d = 0; d < head_dim; ++d) oh[d] *= inv;
            } else {
                for (int32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
            }

            if (smax_all != nullptr) smax_all[ji] = smax;
            if (ssum_all != nullptr) ssum_all[ji] = ssum;
        }
    });
}
'''

start = s.find('void sparse_attn_batch(')
assert start > 0
# 找函数体的第一个 '{'（签名之后）
k = s.find('{', start)
assert k > start
depth = 0
end = -1
for p in range(k, len(s)):
    ch = s[p]
    if ch == '{':
        depth += 1
    elif ch == '}':
        depth -= 1
        if depth == 0:
            end = p
            break
assert end > 0

s = s[:start] + HELPER + NEW + s[end + 1:]
io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('patched (brace-matched), old span', end - start, 'chars')
