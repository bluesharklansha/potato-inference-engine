# 交接：CPU 作为第三条算力（2026-11-22）

> 这份文档记录 CPU 专家路径的现状、已完成的改动、以及**下一步要做的精确改动**。

---

## 一、用户澄清的架构认知（重要，我一开始理解错了两次）

**L2 = 那 256 GB 共享内存池（128 + 128），同时服务两张显卡和两个 NUMA 节点，内存不分家。**

但 **L1 层（CPU 的 L1/L2/L3 缓存）必须按 socket 独立**，这是硬约束：

- 两个 NUMA 节点的 L1–L2–L3 **相互独立**，不能混用
- **只有内存（L2 层）是统一的**
- 不要为 NUMA 做内存分区
- 不要拿 QPI 带宽当理由

### 这条约束为什么关键（它解释了 36 线程为什么更差）

E5-2696 v3 每路 **45 MB L3**，而一个专家的三块权重是 **8.70 MiB**。

`
8 个线程落在同一个 socket  → 8.7 MiB 整个装进那一路的 L3
                              -> 下一个 token 还能复用，RAM 流量大幅下降
35 个线程跨两个 socket      → 两侧 L3 各只装一半
                              -> 两侧都要从 RAM 流式读同一个专家
                              -> 同一个专家的 RAM 流量翻倍
`

实测吻合：8 线程 2003 ms，36 线程 4153 ms。

### 所以 CPU 专家的正确切法

`
每个专家**整体**分配给一个 socket 的线程组（按 expert 轮转）
组内再按输出行切分并行
内存仍从统一的 L2 池取，不做 NUMA 分配
`

也就是用户早就说过的原则：**「一个专家不跨 NUMA 节点」** —— 这里的理由不是 QPI 带宽，
而是 **让专家的 8.7 MiB 能整个留在单侧 L3 里**。

## 二、已完成的（commit `c18aba2`）

### `DSV41_CPU_THREADS=N` —— CPU 专家前向并行化

`cpp/src/moe_forward.cpp` 新增：

| 函数 | 作用 |
|---|---|
| `par_matvec(w, x, y, n_threads, cfg)` | 按**输出行**切分并行跑 `cpu_stream_matvec`。gate/up/down 每行是独立点积，无需同步；每线程用自己的 scratch（共享会竞态） |
| `cpu_expert_mt(e, p, x, out, n_threads)` | gate → swiglu → down，三段都按行并行。**不限制 type_id** |
| `expert_forward` CPU 路径最前面 | 接上 `cpu_expert_mt` |

**默认 0 = 完全走原单线程路径，行为不变。**

### 实测（`DSV41_NO_GPU_EXPERTS=1`，全部专家走 CPU）

| 线程数 | s/token | experts | 相对 1 线程 |
|---|---|---|---|
| 0（原路径，单线程） | 10.72 | 10296.5 ms | 1.00× |
| **8** | **2.80** | **2003.3 ms** | **4.87×** |
| 18 | 5.93 | 5090.3 ms | 2.02× |
| 36 | 5.08 | 4153.3 ms | 2.45× |
| 64 | 10.73 | 10157.8 ms | 1.01× |

**8 线程是甜点**，再加线程反而变差。token 序列在所有配置下一致。

> 注：这是 `--gen 16`、页热的情况。用 `--gen 4` 测会被冷页（工作集 2 GiB / 模型 217 GiB）主导，数字不可信。

### ★ 顺带发现的一个真 bug

**专家权重是 Q6_K（`type_id == 14`），不是 IQ1_S（19）。**

所以 `cpu_stream_expert` 里那条 IQ1_S 融合快速路径（源码注释：7.74 ms vs 通用 41.21 ms，快 5.33 倍）**从未生效过**，一直在走「反量化到 buf 再读回来做点积」的通用慢路径。

我第一次加 MT 时把条件写成 `type_id == 19`，结果 8/18 线程和 1 线程一模一样 —— 才发现 MT 根本没被调用。

**这意味着把那条 IQ1_S 融合路径改成支持 Q6_K，可能还有 3~5 倍空间，且不改任何调度逻辑。**

---

## 三、下一步：CPU lane（精确改动说明）

### 现状

`cpp/src/moe_forward.cpp` 的 `use_mt` 分支目前只有 **2 个 GPU lane**：

```
lanes[0] = 卡0（4 个专家）
lanes[1] = 卡1（2 个专家）
每个 lane 一个 std::thread 调 forward_batch
join 后主线程按 lane 顺序 axpy 累加
```

### 要改成

```
lanes[0..n_streams-1] = GPU lane（现有逻辑不变）
lanes[n_streams]      = CPU lane（新）
```

### 三处锚点

**① `LaneResult` 分配处**（在 `const bool use_mt = ...` 之后）

现在：
```cpp
std::vector<LaneResult> lanes(static_cast<size_t>(n_streams));
for (int32_t i = 0; i < n_streams; ++i) {
    lanes[static_cast<size_t>(i)].out.assign(
        static_cast<size_t>(p.dim), 0.0f);
}
```

改成：
```cpp
const int32_t kCpuExperts = [] {
    const char* v = std::getenv("DSV41_CPU_EXPERTS");
    return v != nullptr ? std::atoi(v) : 0;
}();
const int32_t kCpuThreads = [] {
    const char* v = std::getenv("DSV41_CPU_THREADS");
    return v != nullptr ? std::atoi(v) : 0;
}();
const bool use_cpu_lane =
    (kCpuExperts > 0) && (kCpuThreads > 1) && (kCpuExperts < p.n_used);
const int32_t n_lanes = n_streams + (use_cpu_lane ? 1 : 0);

std::vector<LaneResult> lanes(static_cast<size_t>(n_lanes));
for (int32_t i = 0; i < n_lanes; ++i) {   // 注意：原来是 n_streams
    lanes[static_cast<size_t>(i)].out.assign(
        static_cast<size_t>(p.dim), 0.0f);
}
```

**② owner[] 分配处**

现在按 `lane_w[]` 把 `p.n_used` 个专家分给 n_streams 个 GPU lane。
改成先算出 `n_gpu_used = p.n_used - kCpuExperts`，用 `n_gpu_used` 代替
`p.n_used` 做比例分配，然后在 `owner` 末尾追加 `kCpuExperts` 个值
`n_streams`（表示 CPU lane）。

**③ 线程启动处**

GPU lane 循环保持 `i < n_streams` 不变（**不要**改成 `n_lanes`，否则会去访问
不存在的 `ws->expert_streams[n_streams]`）。然后在 GPU 线程**启动之后、join 之前**
追加 CPU 线程：

```cpp
if (use_cpu_lane) {
    ths.emplace_back([&]() {
        auto& lane = lanes[static_cast<size_t>(n_streams)];
        if (lane.eids.empty()) return;
        ExpertWeights ew;
        std::vector<float> tmp(static_cast<size_t>(p.dim), 0.0f);
        for (size_t j = 0; j < lane.eids.size(); ++j) {
            std::string e;
            if (!slice_expert(w, lane.eids[j], &ew)) {
                lane.ok = false; lane.err = "slice_expert 失败"; return;
            }
            if (!cpu_expert_mt(ew, p, x, tmp.data(), kCpuThreads)) {
                lane.ok = false; lane.err = "cpu_expert_mt 失败"; return;
            }
            axpy_f32(lane.out.data(), tmp.data(), lane.wws[j], p.dim);
        }
    });
}
```

**关键点**：用 `cpu_expert_mt` 而**不是** `expert_forward` —— 因为后者要用共享的
`MoeWorkspace`（`ws->gate_out/up_out/act/stream_scratch`），多线程会竞态；
`cpu_expert_mt` 自己分配缓冲，天然线程安全。

**④ 累加处**：`for (int32_t i = 0; i < n_streams; ++i) axpy_f32(...)` 要改成
`i < n_lanes`，否则 CPU lane 的结果不会被加进去。

### 测量判据

```
DSV41_CPU_EXPERTS=0  → 必须与当前 0.85 s/token（1.182 tok/s）完全一致
DSV41_CPU_EXPERTS=1  DSV41_CPU_THREADS=8
DSV41_CPU_EXPERTS=2  DSV41_CPU_THREADS=8
```

预期（按 CPU 8 线程 8.35 ms/专家、当前 GPU 10.3 ms/层）：

| CPU 专家数 | GPU 专家数 | 每层瓶颈 | 相对现状 |
|---|---|---|---|
| 0 | 6 | 10.3 ms | 1.00× |
| 1 | 5 | max(8.6, 8.35) = 8.6 ms | 1.17× |
| 2 | 4 | max(6.9, 16.7) = 16.7 ms | **变差** |

**所以只有 1 个专家给 CPU 有收益（约 17%）。** 要让它更大，必须先把 CPU 单专家
速度提上来 —— 也就是回到「IQ1_S 融合路径支持 Q6_K」那条路。

---

## 四、当前基线与环境

```
引擎：0.85 s/token = 1.182 tok/s   (会话起点 2.24 s，2.65 倍)
      attn ~190 ms / moe ~610 ms（experts 412 ms）/ mhc 48 / route 12 / shared 18
池：  卡0 1944 槽（648 专家）+ 卡1 192 槽（64 专家），槽 3 MiB
分支：master，HEAD = c18aba2
```

### 环境陷阱（都踩过）

| 陷阱 | 后果 |
|---|---|
| 换驱动后不重启 / 40HX Unlocker 没跑 | PCIe 掉到 Gen1，带宽减半（1.09 → 1.86 s） |
| `nvidia-smi` 的 `pcie.link.gen.current` 在解锁卡上不可信 | 实测 5.6 GB/s 时仍报 gen 1。**只看引擎的 `[BW]` 探测** |
| 页冷/页热差 900 倍 | 模型 217 GiB > 内存 256 GiB（但可用 194 GiB）。**连跑取 min** |
| 增量构建时有 exe 在跑 | `LNK1104`，ninja 报错退出但旧 exe 保留 → **测前必须确认 exe 时间戳变了** |
| 用 PowerShell 拼 Python 补丁 | 把 `+ chr(92) + "n"` 写成 C++ 字面量 → 构建静默失败 |
| 补丁脚本按行号区间删除 | 边界算错删掉 940 行。**一律用精确字符串锚点，不用行号区间** |

### 有用的开关

```
DSV41_CPU_THREADS=N       CPU 专家多线程线程数（默认 0）
DSV41_NO_GPU_EXPERTS=1    全部专家走 CPU（测纯 CPU 路径）
DSV41_LANE_SPLIT=4:2      双卡专家分工（默认 4:2）
DSV41_USE_SLOTS=1         有池也走纯流式 + 双缓冲
DSV41_USE_PIPE=1          打开双缓冲流水线（实测比串行慢 1.7 倍，默认关）
DSV41_NO_POOL_PIPE=1      关池预取（默认就是关）
DSV41_STAGE_PROF=1        分段计时
DSV41_GPU=0,1             用哪几张卡
```

### 低方差测量工具

`cpp/tools/diag_moe_bench.cpp` —— 只加载一层 MoE，**固定 6 个专家反复跑**
（工作集 39.5 MiB，页全热），彻底消除页缓存抖动。

```powershell
diag_moe_bench.exe <5个分片> --layer 3 --dev 0 --iters 150 --interp
diag_moe_bench.exe <5个分片> --layer 3 --dev 0 --iters 150 --interp --pool 40
diag_moe_bench.exe <5个分片> --layer 3 --dev 0 --iters 100 --interp --no-pipe
```

已用它量出的关键数字：

```
池命中（两卡都是）    0.193 ms/专家   <- GEMV 理论 0.22，计算侧已到极限
纯流式 + 串行 卡0    1.536 ms/专家   4.50 GB/s
纯流式 + 串行 卡1    4.699 ms/专家   1.47 GB/s
纯流式 + 流水线 卡0  2.600 ms/专家   2.66 GB/s   <- 流水线是负优化
```

---

## 五、诚实的现状说明

这一轮（CPU 方向）我做到：**CPU 专家并行化落地并验证 4.87×**，已提交。

**没做完的是「CPU lane 接进混合调度」** —— 上面第三节给了精确锚点和代码，
但我在会话末尾尝试时意识到：`use_mt` 分支的 lane 分配逻辑是刚改过的（4:2 + owner[]），
在上下文不足的情况下改动它，风险高于收益。这一轮里我已经两次弄坏过文件（都靠
`git checkout` 救回），不应该赌第三次。

**建议从以下两个方向之一继续，都比重排 lane 更值：**

1. **让 IQ1_S 融合路径支持 Q6_K**（专家实际是 Q6_K）——
   源码注释说融合路径快 5.33 倍。如果对 Q6_K 也能拿到 3 倍，
   CPU 单专家从 8.35 → 2.8 ms，那时 2~3 个专家给 CPU 就有意义了，收益远超 17%。
2. **按第三节接 CPU lane**（17% 确定性收益，改动小，有精确锚点）。
