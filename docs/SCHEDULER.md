# 分层搬运调度器

`cpp/include/tier_scheduler.hpp` + `src/tier_scheduler.cpp`

这是项目最初的目标：按 token 把专家从低层搬到高层，隐藏延迟。

## 它解决的问题

每个 token 需要 6 个路由专家 + 1 个共享专家。它们可能分布在
L1(显存/内存) / L2 / L3(傲腾) / L4(SSD) / L5(GGUF) / L6(网络)。

调度器必须在 GPU 算当前 token 的同时，把下一批数据搬上来。

## 三个硬约束

1. **专家整体搬运，绝不跨 unit 拆分**
2. **预取不能饿死当前 token 的必需搬运** —— 必须留带宽预算
3. **链路不对称时按 unit 实际带宽分配**（本机 Gen1 x8 ×2 = 4 GB/s）

## 核心结构

```cpp
struct CopyTask {
    int32_t layer, expert;
    Tier    from, to;
    int32_t to_unit;
    int64_t bytes;
    bool    speculative;   // 是否预取产生
};

struct TokenPlan {
    std::vector<CopyTask> critical;   // 本 token 计算前必须完成
    std::vector<CopyTask> prefetch;   // 可在计算间隙执行
    int64_t critical_bytes, prefetch_bytes;
    double  critical_seconds, prefetch_seconds, total_seconds;
    bool    prefetch_throttled;
};
```

## 链路带宽表

`build_link_table` 的关键逻辑：**所有 unit 的带宽都参与「取最慢」**。

这是修过的一个真实 bug。早期版本：

```cpp
// 先用 GPU 的 2 GiB/s 填
for (GPU unit) set(L5 -> L1, 2 GiB/s);
// 再用 CPU 的 17 GiB/s 无条件覆盖
for (CPU unit) set(L5 -> L1, 17 GiB/s);   // ← 把 PCIe 瓶颈掩盖了
```

结果 L5→L1 被算成 17 GiB/s，而实际 PCIe 只有 2 GiB/s。
**规划出的速度会比现实乐观 8.5 倍。**

修正后：

```cpp
void set_if_slower(...) {
    const int64_t cur = t.get(from, to);
    if (cur == 0 || b < cur) t.set(from, to, b);
}
// 所有 unit 一起比
for (int from = 2; from <= 6; ++from)
    for (const auto& u : storage.units)
        set_if_slower(t, from, L1, u.bandwidth_bytes_per_sec);
```

本机实测结果：

```
L6 网络 -> L1   2.000 GiB/s
L5 GGUF -> L1   2.000 GiB/s
L4 SSD  -> L1   2.000 GiB/s
L3 傲腾 -> L1   2.000 GiB/s
L2 内存 -> L1   2.000 GiB/s
```

全部被 PCIe 卡在 2 GiB/s——**这就是真实瓶颈**。

## 耗时估算

同一条链路上的搬运**串行累加**，不同链路取**最大值**（可并行）：

```cpp
std::map<int64_t, double> per_link;   // key = from*8+to
for (task) per_link[key] += task.bytes / bw(from, to);
return max over per_link;
```

本机把所有层都压到 L5→L1 这一条，所以 6 个专家是串行的：
`6 × 6.912 MB / 2 GiB/s = 19.3 ms`，即单 token 约 **52 tok/s** 上限。

## 预取带宽预算

```cpp
allowed_bytes = bw(L5->L1) * budget_ratio * step_seconds;
```

`step_seconds` 是本 token 的预估计算耗时。窗口越短，预算越小，预取越少。

实测（本机 2 GiB/s，ratio=0.6）：

| 窗口 | 预算 | 可预取专家数 |
|---|---|---|
| 10 ms | 12.9 MB | ~1 |
| 50 ms | 64.4 MB | ~9 |
| 1 s | 1.29 GB | 不限（全部 24 个） |

这个约束是必要的：**无限制预取会与临界搬运抢同一条 PCIe**。
你的 GPU1 只有 2 GB/s，预取错了就是纯亏损。

## 总延迟

```cpp
total = critical_seconds + max(0, prefetch_seconds - step_seconds);
```

保守估计：预取只能在计算窗口内被隐藏，超出部分算进延迟。

## 测试（23 项）

| 测试 | 覆盖 |
|---|---|
| `link table` | 取最慢而非最新；L1→L1 大带宽 |
| `no copy in L1` | 专家已在 L1 时零搬运 |
| `all from disk` | 6 个专家全从 L5，耗时 = 6×6.912MB / 2GiB/s |
| `prefetch budget` | 短窗口裁剪、长窗口全取 |
| `budget ratio` | 0.2 比 0.8 取得少 |
| `layer indexing` | `layer*384+expert` 映射正确 |
| `out of range` | 越界专家/层号不崩溃 |
| `stats` | 累计统计准确 |
| `parallel links` | 同链路串行累加 |

## 尚未实现

调度器目前只**生成计划**，不执行搬运。缺的两块：

1. **实际拷贝** —— 需要 CUDA 的 `cudaMemcpyAsync` 在独立 stream 上跑，
   与计算 stream 用 event 同步。当前只有 IQ1_S 的反量化 kernel，
   还没有搬运层。
2. **双缓冲管理** —— ping-pong 的显存分配与生命周期。

这两块要等 CUDA 侧的搬运接口写出来。
