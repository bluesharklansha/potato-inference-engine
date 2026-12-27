import io

P = r'F:\DSH工作区\推理引擎\cpp\src\moe_forward.cpp'
s = io.open(P, encoding='utf-8', errors='ignore').read().replace('\r\n', '\n')

if 'prefer' in s:
    print('已经改过')
    raise SystemExit(0)

A = '        std::atomic<int32_t> next_expert{0};\n'
i = s.find(A)
assert i > 0
ADD = A + '''
        // ---- 先看驻留卡：哪个专家已经在某张卡的池里 -> 优先派给那张卡 ----
        //
        // 之前是纯「谁先抢到谁算」，不看池。同一个专家可能被两张卡各加载一份；
        // 实测常驻池总命中率只有 21%（卡0 35.6%、卡1 5.8%）。
        // 这里只做一次 peek（不搬运），命中的就预留给对应卡的 lane 直接算。
        std::vector<int32_t> prefer(static_cast<size_t>(p.n_used), -1);
        for (int32_t k = 0; k < p.n_used; ++k) {
            const int32_t eid = r.experts[static_cast<size_t>(k)];
            for (int32_t si = 0; si < n_streams; ++si) {
                ExpertStream* s2 = ws->expert_streams[static_cast<size_t>(si)];
                if (s2 == nullptr || !s2->ready()) continue;
                ExpertResidentPool* pl = s2->resident_pool();
                if (pl == nullptr) continue;
                if (pl->peek(ws->last_layer, eid, 0) != nullptr) {
                    prefer[static_cast<size_t>(k)] = si;
                    break;
                }
            }
        }
        std::vector<std::vector<int32_t>> reserved(static_cast<size_t>(n_streams));
        for (int32_t k = 0; k < p.n_used; ++k) {
            const int32_t si = prefer[static_cast<size_t>(k)];
            if (si >= 0 && si < n_streams) {
                reserved[static_cast<size_t>(si)].push_back(k);
            }
        }
'''
s = s[:i + len(A)] + ADD[len(A):] + s[i + len(A):]

# GPU lane: first_round + reserved handling
G0 = '                bool bret = true;\n                while (true) {\n'
j = s.find(G0)
assert j > 0, 'gpu lane anchor'
NEWG = '''                bool bret = true;
                bool first_round = true;
                while (true) {
'''
s = s[:j] + NEWG + s[j + len(G0):]

G1 = '''                    lane.eids.clear();
                    lane.wws.clear();
                    lane.eks.clear();
                    while (static_cast<int32_t>(lane.eids.size()) < kPullGpu) {
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) break;
'''
k = s.find(G1)
assert k > 0, 'gpu claim anchor'
NEWG1 = '''                    lane.eids.clear();
                    lane.wws.clear();
                    lane.eks.clear();
                    // 第一轮先拿「驻留卡就是本 lane」的任务（不参与争抢）
                    if (first_round) {
                        first_round = false;
                        for (int32_t kk : reserved[static_cast<size_t>(i)]) {
                            lane.eids.push_back(r.experts[static_cast<size_t>(kk)]);
                            lane.wws.push_back(r.weights[static_cast<size_t>(kk)]);
                            lane.eks.push_back(kk);
                        }
                    }
                    while (static_cast<int32_t>(lane.eids.size()) < kPullGpu) {
                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) break;
                        // 驻留任务已经预留给对应的卡，别的 lane 不抢
                        if (prefer[static_cast<size_t>(k)] >= 0) continue;
'''
s = s[:k] + NEWG1 + s[k + len(G1):]

# CPU lane: skip reserved tasks
C1 = '''                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) {
                            // 领到越界：把名额还回去，别让 cpu_taken 虚高
                            (void)cpu_taken.fetch_sub(1, std::memory_order_relaxed);
                            break;
                        }
'''
m = s.find(C1)
assert m > 0, 'cpu claim anchor'
NEWC1 = '''                        const int32_t k = next_expert.fetch_add(1);
                        if (k >= p.n_used) {
                            // 领到越界：把名额还回去，别让 cpu_taken 虚高
                            (void)cpu_taken.fetch_sub(1, std::memory_order_relaxed);
                            break;
                        }
                        if (prefer[static_cast<size_t>(k)] >= 0) {
                            // 驻留任务留给对应的卡：把名额退回去，继续领下一个
                            (void)cpu_taken.fetch_sub(1, std::memory_order_relaxed);
                            continue;
                        }
'''
s = s[:m] + NEWC1 + s[m + len(C1):]

io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('patched decode residency-first dispatch')
