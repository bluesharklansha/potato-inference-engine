# Engram 查表用 RT Core 加速 —— 判定与实测

> 分支 `master`，HEAD `0fabc31`。实测机器：2× CMP 40HX（8 GiB each），RAM 262,051 MiB（256 GiB），
> CUDA 13.3，模型 `E:\dsv41\ud-iq1s\` 5 个分片。
> 工具：`cpp/tools/diag_engram_rt.cpp`、`cpp/tools/diag_engram_rt_gpu.cu`（本次新增，CMakeLists 只追加 target）。

## 结论先行

**1. Engram 用 RT Core 加速：不能做。** 而且这次的否决理由比前两次**更硬**：

前两次（KV 检索、MoE 路由）的否决是「RT Core 没有内积原语，MIPS 上界 `ub = x·c + |x|·r` 算不出来」。
Engram 连这一步都到不了 —— **它根本没有查询向量**。它是 `id = (XOR(t_i·m_i)) % prime + offset`，
一个整数模运算，每列候选集**恰好等于 1**。没有距离、没有近邻、没有 top-k、没有排序、没有上界函数。
BVH 能回答的唯一问题是「这条射线碰到哪个图元」，而 engram 要回答的是「这个整数是几」。
**没有可剪枝的搜索空间，也就没有 RT Core 的着力点** —— 这不是实现好坏的问题。

**2. 会不会浪费 PCIe：不会，差 4~7 个数量级。**

| 项 | 每 token 字节 | 折合时间 @5.6 GB/s | 占 850 ms |
|---|---|---|---|
| 哈希表（48 行 × 144 B） | 6,912 B = 6.75 KiB | **1.234 µs** | **0.000145%** |
| 哈希表（页粒度最坏情况，48 页） | 196,608 B = 192 KiB | 35.1 µs | 0.0041% |
| `engram_kv` 稠密权重（**已常驻显存，实际 0**） | 246.09 MiB | 42.9 ms | 5.05% |

一个专家的 8.70 MiB 是 engram 每 token 字节数的 **1320 倍**。
**给 engram 做 GPU 加速不会省 PCIe，反而会新增 PCIe**（多一次 H2D + 一次 launch）。

---

## 1. Engram 到底是什么结构（代码 + 真实权重求证）

### 1.1 是纯 hash 表，不是相似度检索

官方 `E:\dsv41\docs\reference\engram.py:160-184`（`NgramHashState.forward`）：

```
tokens   = [t[pos], t[pos-1], t[pos-2], t[pos-3]]      # 4-gram，越界/DEAD 填 pad_id
rolling  = tokens[0] * mult[0]
for i in 1..3:
    rolling = rolling XOR (tokens[i] * mult[i])
    hashes.append(rolling % primes[i-1])              # 每个 (ngram,head) 独立质数桶
return cat(hashes) + offsets
```

`engram.py:312-325`（`ParallelEngramEmbedding.forward`）用 `F.embedding(local_indices, weight)` ——
就是一次行 gather，O(1)。

**所以：`candidate set = 1`。** 每个 (n-gram 阶数, head) 列通过模质数得到**唯一一个**行号，
没有第二候选，没有需要打分的集合。

### 1.2 每 token 24 列 × 2 层

`config.json` 实测：`engram_max_ngram_size=4`、`engram_n_heads=8` →
`n_hash_cols = (4-1) × 8 = 24`。`engram_layer_ids=[1,14]` → 每 token 两层各一次，共 **48 次取行**。

> **参数纠正**：任务书里的 `n_heads=64 / head_dim=512` 是**注意力**的参数。
> Engram 用自己的 `engram_n_heads=8 / engram_head_dim=256`（`config.json:63-64`）。
> 所以是 24 列，不是 192 列；每行 256 个 fp8/iq4 值，不是 512。

### 1.3 `candidate_block_size` / `candidate_topk_blocks` **与 engram 无关**

两者属于 **DSA 注意力候选块预筛**，不是 engram：

- `config.json:37-39`：`candidate_source_layer=20`, `candidate_topk_blocks=2048`, `candidate_block_size=8`
- `model.py:98-101` 注释：`candidate pre-filtering: candidate_source_layer < 0 turns it off`
- `model.py:570-576`：
  ```python
  if self.is_candidate_source:        # layer 20
      shared_attn.candidates = select_candidate_blocks(index_score, compress_lens,
                                                       candidate_topk_blocks, candidate_block_size)
  elif self.uses_candidates:          # layer 24/28/32/36
      index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)
  ```

**它确实已经在做分块预筛**：从压缩后的 KV 里按块（8 token）选 top-2048 块 = 16,384 个候选 token
（序列 65,536），后续层只在这些块内打分。这是**两级粗筛**，已经是剪枝。

**但它在注意力路径上，不在 engram 上** —— 换句话说，这个模型里唯一「候选集 > 1、有剪枝空间」的地方
正是**负结论 1 的地盘**（Attention 稀疏 KV 检索，实测 BVH 慢 8.9~44.5 倍）。
Engram 这边**没有任何类似结构可以复用**。

---

## 2. 表有多大（从 GGUF 量，非估算）

`diag_engram_rt` 第 1 节直接遍历 GGUF 张量目录：

| 张量 | 形状 | 类型 | 大小 |
|---|---|---|---|
| `per_layer_token_embd.weight` | (256, 768022850) | IQ4_NL | **105,471.89 MiB = 103.00 GiB** |
| `blk.1.engram_kv.weight` | (6144, 25600) | Q6_K | 123.05 MiB |
| `blk.14.engram_kv.weight` | (6144, 25600) | Q6_K | 123.05 MiB |
| `blk.1.engram_gate.weight` | (5120, 4) | F32 | 0.08 MiB |
| `blk.14.engram_gate.weight` | (5120, 4) | F32 | 0.08 MiB |

- 表：`768,022,850 行 × 256 值 × 144 B/行` = **103.00 GiB**，**196.61 G 参数**
  （= 模型卡说的「196B 条件记忆」；两段分别是 `384,006,168 + 384,016,682` 行）
- 每行 144 B = 256/32 × 18（IQ4_NL 每 32 权重 18 B）
- 布局：2 张表 × 24 个质数桶，每桶约 16,000,057 行（`engram_meta.cpp` 反推，实测 offsets 递增）
- 稠密部分合计：246.09 MiB（`engram_kv`）+ 0.16 MiB（`gate`）
- **engram 总足迹 103.24 GiB**

---

## 3. 问题 2：PCIe 代价（数值答案）

### 3.1 哈希表部分：每 token 6.75 KiB

48 行 × 144 B = **6,912 B/token**（两层）。除以 5.6 GB/s：

```
6912 B / 5.6 GB/s = 1.234 µs = 0.001234 ms   ->  850 ms 的 0.000145%
```

最坏情况（每行独占一个 4 KiB 页，48 页 = 192 KiB）：**35.1 µs = 0.0041%**。

**而且现在它根本不走 PCIe**：表由 CPU 从 mmap 直接读。只有拿到的 24 个 256 维嵌入（fp32 24 KiB）
需要喂给 GPU 的 `engram_kv` GEMV —— 那也已经包含在现有的 1.1 ms 里。

### 3.2 `engram_kv` 部分：真正的稠密权重，但已常驻

```
246.09 MiB / 5.6 GB/s = 42.9 ms = 850 ms 的 5.05%    （@8.6 GB/s 是 27.9 ms / 3.29%）
```

**如果**每 token 都从 RAM 流一遍，这是 5% —— 那才是真的值得担心的数字。
但 `engram_forward.cpp:123-127` 已经把它挂到 `GpuWeightStore`：

```cpp
if (store && store->ready()) {
    if (const GpuTensor* g = store->ensure(loader, kv_name, nullptr)) out->wkv.gpu = g;
}
```

246 MiB 在 8 GiB 显存里毫无压力 → **每 token 实际 0 字节 PCIe**。

### 3.3 回答

> **不会浪费 PCIe。** 哈希表 6.75 KiB/token（1.2 µs，0.0001%），稠密部分已常驻显存（0）。
> 真实开销是 **~2.2 ms/token**（§6.1 实测，两层注入 × 1.1 ms）= 850 ms 的 **0.26%**。
> 给它做 RT Core 加速，只会往 PCIe 上加东西。

---

## 4. 问题 1：RT Core 原理性判定

### 4.1 RT Core 的原语清单

只有两种求交：**ray-triangle**、**ray-AABB**（三角形和轴对齐盒）。
BVH 遍历的作用是：用射线的方向/原点，排除掉包围盒没被碰到的子树。

### 4.2 Engram 需要的是什么

```
id[c] = (XOR_i (t[pos-i] * mult_i)) % prime[c] + offset[c]     c = 0..23
row   = table[id[c]]                                          # 144 字节
```

这是**整数模运算 + 一次地址计算**。没有射线、没有方向、没有原点、没有查询向量、没有候选集。

**关键点：这里连「缺少内积原语」都不是瓶颈。** 前两次的瓶颈是 RT Core 算不了 d 维内积，
所以上界函数写不进图元。这次更彻底 —— **engram 没有任何需要「算」的东西**，
只有「查」。RT Core 甚至不接受「一个整数索引」这种输入。

### 4.3 定量：如果硬套上次的失败判据

上次 MoE 的判据是 `slack / topk_span`（候选跨度 ÷ 想要的 k）：

| 场景 | topk | span | slack/topk_span | 结果 |
|---|---|---|---|---|
| MoE 路由（真实权重） | 6 | — | **103× / 159×** | 已失败 |
| MoE 路由（合成数据） | 6 | — | 52× | 已失败 |
| **Engram** | **1** | **16,000,057**（桶大小） | **16,000,057×** | 差 155,340 倍 |

**而且这个比值无法被数据几何改善**（MoE 那次还能说「若真实权重有簇结构，结论会翻转」）：

实测三种 token 流的行号统计（`diag_engram_rt` 第 4 节，5 万 token，只统计行号不碰数据）：

| token 流 | 每 token 不同行（共 48） | 相邻位置重复率 | 工作集 / 全表 |
|---|---|---|---|
| Zipf（近似自然语言） | 45.5 | **0.0000%** | 0.293% |
| 均匀随机 | 48.0 | **0.0000%** | 0.312% |
| 重复文本（强局部性） | 0.1 | **0.0000%** | 0.0002% |

**Zipf 流与均匀随机流的缓存行为几乎一样** —— 这是「没有可利用结构」的直接证据：
自然语言的 n-gram 频率偏斜被 4-gram 哈希 + 模质数**完全打散了**。

LRU 命中率（第 5 节，纯 id 模拟）：

| 容量 | Zipf 命中 | 均匀命中 | 容量占全表 |
|---|---|---|---|
| 16 MiB | 2.70% | 0.01% | 0.0152% |
| 64 MiB | 4.66% | 0.05% | 0.0607% |
| 256 MiB | 6.23% | 0.15% | 0.2427% |
| 1 GiB | 5.28% | 0.09% | 0.9709% |

**命中率基本跟着「容量占全表比例」走** —— 加缓存只能线性买命中，没有结构红利。

### 4.4 阳性对照：为什么这次做不了

上一轮 MoE 做过阳性对照（人造 8 个紧簇 → 剪掉 86% 内部节点、MAC 0.17×），
证明负结论是**数据几何**的性质。**Engram 这边这个实验不可构造**：

> 阳性对照的前提是「存在一个查询向量，且候选向量的打分有簇结构」。
> Engram **没有查询向量** —— 行号由 token id 的模运算直接给出。
> 没有东西可以聚簇，也就没有「如果数据更友好就能剪枝」这个假设空间。

作为替代，我做了**能证明「工具确实能看见结构」的对照**：重复文本流的
`distinct rows/token = 0.1`（vs 48），工作集降到全表的 0.0002%。
也就是说，**当结构真的存在时，这个统计能明确地看见它**；而在自然语言 + 随机流下看到的是 45.5~48/48 与 0% 重复。
这已经是「engram 的访问在几何上就是纯随机」的充分证据。

### 4.5 定量：BVH 与 launch 的硬下界

给 384M 行建 BVH（8 行/叶，32 B/节点）：

```
叶 48.0 M，内部节点 48.0 M
2.86 GiB / 层  ->  5.72 GiB / 两层   >  单卡 8 GiB 显存
```

**加速结构本身就装不下**，必须每 token 过 PCIe —— 还没开始就已经输了。

kernel launch（本机实测见 §5）：

```
每 token 需要 2 次 launch（层 1、14）
2 × 18.6~20.9 µs = 37.2~41.8 µs
而 CPU 做完整个 engram 查表（48 行取行 + IQ4_NL 反量化）= 14.9 µs
-> 2 次 launch = 整个 CPU 查表的 2.12 倍
```

**即使假设 RT Core 遍历耗时为零、取行耗时为零，光 launch 就已经输 2 倍。**

---

## 5. 实测数据全表

### 5.1 CPU 侧（`diag_engram_rt`，页全热，连跑取 min）

| 项目 | 实测 | 条件 |
|---|---|---|
| 纯哈希（48 个行号，2 层） | **0.47~0.54 µs/token** | 3 次运行 |
| 哈希 + 48 行取行 + IQ4_NL 反量化 | **14.3~15.3 µs/token**（442~460 MiB/s） | RAM slab，页热 |
| 真实 mmap 热点（层 1，24 行，各碰 1 字节） | **2.66~4.23 µs/token** | 页缓存命中 |
| 真实 mmap 冷点（同上） | **149 µs ~ 17.6 ms/token** | 首次触碰，从盘随机读，**跨运行波动极大** |
| 完整注入（`diag_engram_cost`，wkv 在 GPU） | **首次 2.7 ms / 热 1.1 ms** | 单层单次 |

> 冷点的巨大波动是**盘的状态**，不是代码：两次运行分别是 149 µs 和 17.6 ms（相差 118 倍）。
> 这就是「页冷/页热差 900 倍」在 engram 上的体现，也是 engram 唯一真实的风险（见 §7.3）。

### 5.2 GPU 侧（`diag_engram_rt_gpu`，dev 0，空转 227 ms 升频后）

| 项目 | 实测 |
|---|---|
| SM 频率（`clock64` 自旋测得）：空闲 → 升频后 | **300 → 1763~1938 MHz**（5.9~6.5×，证实必须升频） |
| kernel launch（背靠背摊薄） | 18.6~20.3 µs |
| kernel launch（每次同步，单次延迟） | **19.5~20.9 µs** |
| H2D 3,456 B（pinned） | 18.3 µs |
| H2D 6,912 B（pinned） | 18.4~19.1 µs |
| H2D 6,912 B（真实 mmap 表） | 21.8~22.8 µs |
| H2D 196,608 B（48 页，pinned） | 47.7~48.9 µs |
| H2D 196,608 B（真实 mmap） | 68.0~70.1 µs |
| H2D 32 MiB 大块带宽 | **5.58~5.70 GB/s**（与引擎 `[BW]` 的 5.6 一致） |
| GPU 取行+反量化（表常驻，1 token / 48 次） | **19.4~22.2 µs**（几乎全是 launch） |
| GPU 取行+反量化（8 token / 384 次） | 24.3~24.9 µs |
| GPU 取行+反量化（64 token / 3,072 次） | 63.5~64.0 µs |

**注意 6.9 KB 的 H2D 是 18.4 µs —— 和一次空 launch（18.6 µs）一样。**
说明这个尺寸下**传输时间完全被 launch 延迟吃掉**，1.2 µs 的「理论 PCIe 时间」根本不成立。

### 5.3 三者的对比（这就是最终判据）

```
CPU 完整 engram 查表（48 行取行 + 反量化）   14.9 µs
GPU 下界（1 次 launch + 6.9 KB H2D）       18.4 µs   <- 还没算取行、反量化、wkv
GPU 下界（2 次 launch，两层）              37.2 µs
```

**CPU 已经是赢的，而且不需要改任何东西。**

---

## 6. 顺带发现（都和 RT Core 无关，但会影响你怎么看数字）

### 6.1 `engram_ms` 是个死字段 —— 850 ms 里看不见 engram

`cpp/include/block_forward.hpp:67` 声明了 `double engram_ms = 0;`，注释写着「在 transformer 里另计」。
但全仓库**没有任何地方给它赋值**（`grep engram_ms` 只有 2 处命中：声明 + 打印）。

所以 `DSV41_STAGE_PROF=1` 输出里那一行 **`engram 0.0` 永远是 0，不是测量结果**。

**engram 其实是在跑的**（不是被跳过）：

- `DSV41_ENGRAM_LOAD_DIAG=1` → `[ELOAD] layer=1 OK wkv(n_in=6144 n_out=25600 type=14) gate.size()=20480`，层 14 同
- `DSV41_ENGRAM_STATS=1` → `[ECALL] l=14 valid=1 pos=0 wsEmbed=6144 wsHash=24`
- 独立数值证据：本机 `dsv41_e2e_test` 单步前向的 top-5 logits
  = `5:14.0943 201:12.8294 372:12.1370`，与 `docs/ALIGN-2026-11-15.md:97` 记录的
  **「engram 开」**值 `14.094268 / 12.829449 / 12.137009` **逐位吻合**
  （「engram 关」是 `14.095085 / 12.818177 / 12.126870`，可区分）

**结论：当前 0.85 s/token 里 engram 的成本是「未计量的 ~2.2 ms」（两层 × 1.1 ms），
落在 `总计 - attn - moe - mhc - head` 的残差里，没有出现在任何一行。**
建议给 `engram_ms` 补上计时（在 `transformer.cpp:946` 附近包一下），否则永远看不见它。
量级上 2.2 ms = 850 ms 的 0.26%，**即使完全优化掉也只有 0.26% 收益**。

### 6.2 环境变量的名字

任务书里写 `DSV41_GPU=0,1`，实际引擎读的是 **`DSV41_GPUS`**（`test_e2e.cpp:115`）。
用错名字时 `GPU 设备: 0 个`，会静默跑成全 CPU（实测 27.18 s/token，不是 0.85 s）。

### 6.3 这台机器的 RT Core 工具链现状（严谨表述）

必须避免上次被撤回的那个错误结论。实测：

| 项 | 状态 |
|---|---|
| OptiX 运行时 DLL | **存在**：`C:\Windows\System32\DriverStore\FileRepository\nvaci.inf_amd64_17787f15780d82f9\nvoptix.dll`（+ `nvoptix.bin`） |
| OptiX SDK 头文件/库 | **不存在**：`optix.h` 不在 `D:\CUDA\v13.3\include`，也没有任何 OptiX SDK 目录 |
| Vulkan | **不可用**：`vulkaninfo` → `vkCreateInstance: Found no drivers!`，CMP 40HX 根本没有 ICD，所以 `VK_KHR_ray_query` 无从谈起 |

**正确表述**：这台机器上 Vulkan 的 RT 路径是真的没有（连 ICD 都没有）；
OptiX 的**驱动侧运行时在**，缺的只是 SDK 头文件 —— 所以「RT Core 不可能」这句话对 CUDA/OptiX **是错的**，
但对 Vulkan **成立**。本报告的负结论**不依赖**工具链，而是依赖 §4 的结构性论证：
即使 OptiX 明天就装好，engram 也没有搜索空间可加速。

---

## 7. 如果真要优化 engram（都和 RT Core 无关）

### 7.1 `engram_kv` 常驻显存 —— **已经做了**

246 MiB 走 `GpuWeightStore::ensure` 常驻。历史文档 `HANDOVER.md:818-825` 记的
「CPU 逐行反量化 909 ms / GPU gemv_q6k 18.9 ms」，现在实测完整注入已经是 **1.1 ms（热）**，
说明这条优化已经落地。**不需要再动。**

### 7.2 `candidate_topk_blocks=2048` 是否合适 —— 这问题不属于 engram

它是 DSA 候选块预筛（§1.3），属于注意力路径。而且它已经是两级粗筛，
真要评估应回到负结论 1 的框架（Attention 稀疏检索），不要用 RT Core 重开。

### 7.3 冷页才是 engram 唯一的真风险（收益最大的地方）

```
页热：2.66~4.23 µs/token
页冷：149 µs ~ 17.6 ms/token     （相差 35~4000 倍）
```

103 GiB 的表 + 本机 256 GiB RAM / 204 GiB free → **表可以整个进 OS 页缓存**。
engram 的正确做法是**开机预热一遍并保住这些页**，而不是任何 GPU 加速：

- 预热收益上限：从 17.6 ms → 4.2 µs，**约 4000 倍**
- 对比 RT Core：负收益（§4.5、§5.3）

这也解释了为什么 `EngramCache` 的 1 GiB LRU（≈745 万行，命中 5.28%）意义有限：
**真正起作用的是 OS 页缓存把 103 GiB 全兜住，而不是那 1 GiB 的二级 LRU。**

### 7.4 一个可以考虑的方向（但收益上限 0.26%）

engram 每 token 只产出 24×256 个数（24 KiB fp32），而 `engram_kv` 要读 123 MiB 权重。
**这 123 MiB 的 GEMV 是 engram 成本的绝大部分**（取行+反量化实测只有 14.9 µs，
而热态完整注入 1.1 ms；123 MiB / 1.1 ms ≈ 112 GB/s，符合显存带宽量级），
而它的输入只有 24 KiB —— 典型的「权重带状、激活极窄」，batch=1 时纯带宽受限。
如果将来要合并 kernel（比如把层 1、14 的 `engram_kv` GEMV 与 MoE 的 shared expert
塞进同一个 launch），能省的是 **1~2 次 launch 的 20 µs 级**，不是毫秒级。
**在 850 ms 的盘子里不值得单独做。**

---

## 8. 复现方法

```powershell
# 工具（本次新增，CMakeLists 只追加了 target）
#   cpp/tools/diag_engram_rt.cpp       CPU 侧：GGUF 清单 / 访问模式 / PCIe 数学 / RT Core 判定
#   cpp/tools/diag_engram_rt_gpu.cu    GPU 侧：launch / H2D / 常驻取行的下界

$d = "E:\dsv41\ud-iq1s"
$f = Get-ChildItem $d -Filter *.gguf | Sort-Object Name | ForEach-Object { $_.FullName }

# CPU 侧（约 1 分钟；--real 0 可跳过真实盘读，只跑 id 统计与 RAM 计时）
.\build\diag_engram_rt.exe @f --tokens 30000 --real 200

# GPU 侧（约 1 分钟，内部已含 220 ms 升频空转）
.\build\diag_engram_rt_gpu.exe @f --dev 0

# engram 是否真的在跑（注意是 DSV41_GPUS，不是 DSV41_GPU）
$env:DSV41_GPUS="0,1"; $env:DSV41_ENGRAM_LOAD_DIAG="1"; $env:DSV41_ENGRAM_STATS="1"
$env:DSV41_STAGE_PROF="1"
.\build\dsv41_e2e_test.exe @f --gen 1

# 单层注入成本
.\build\diag_engram_cost.exe @f
```

**测量纪律**（本次都遵守了）：

- GPU 计时前空转 ≥ 150 ms 升频（实测 300 → 1938 MHz，不升频会摆 ±24% 以上）
- 每个数字连跑 5~7 次取 min
- 区分「RAM slab 页热」与「真实 mmap 冷/热」，不混在一起报
- 构建后核对 exe 时间戳（增量构建有 exe 在跑会 `LNK1104`，ninja 报错但旧 exe 保留）
- 只认 `[BW]` 大块探测（实测 5.58~5.70 GB/s），不看 `nvidia-smi` 的 `pcie.link.gen.current`

---

## 9. 三次 RT Core 结论汇总

| | Attention KV 检索 | MoE 路由 top-6 | **Engram 查表** |
|---|---|---|---|
| 有查询向量？ | 有 | 有 | **没有** |
| 候选集大小 | n_kv | 384 | **1** |
| 需要内积上界？ | 需要 | 需要 | **不需要** |
| 数据里有簇结构？ | 部分 | 无（阳性对照可剪 86%） | **不存在该问题** |
| slack/topk_span | — | 103× / 159× | **16,000,057×** |
| 阳性对照可构造？ | — | 可以 | **不可构造** |
| 实测 | BVH 慢 **8.9~44.5×** | MAC ×1.188，墙钟慢 **21~22×** | CPU 14.9 µs vs GPU 下界 37.2 µs |
| 结论 | 负 | 负 | **负（且更根本）** |

三次负结论，三个不同的原因：第一次是**维度/图元数量爆炸**，第二次是**数据几何没有簇结构**，
这次是**根本没有搜索空间**。唯一共同点：RT Core 只有 ray-triangle / ray-AABB，
而这个引擎里所有稀疏结构都是**索引/打分**问题，不是**求交**问题。
