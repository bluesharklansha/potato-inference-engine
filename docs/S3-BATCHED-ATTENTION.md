# S3：attention core 批量化（批量 KV 写入 + 因果分块注意力）

> 分支 `feature/s3-batched-attention`，未合并、未 push。
> 开关 `DSV41_ATTN_BATCH=1`（默认关，decode 路径完全不经过新代码）。

## 一句话结论

新增 `attn_forward_batch`：一次算 n 个 token 的 attention。**n=16 每层 attention
70.8 → 49.6 ms（1.43×）**，其中注意力核心 12.3 → 9.3 ms/层；**同运行对拍
（`DSV41_AB_ATTN=1`）40 层全部 `0.0000e+00`（逐位一致，含 ratio=0/1/2 三种层）**。
每层总时间 n=16 从 295.5 降到 204.7 ms，但其中非 attention 部分也变了
（MoE 抖动 ±70 ms/层），所以「层总时间」不能算 S3 的功劳，只能报 attention 内部数字。

## 改了哪些文件

| 文件 | 内容 |
|---|---|
| `cpp/include/attention_forward.hpp` | 新增 `AttnBatchInputs` / `AttnBatchToken` / `AttnBatchWorkspace` / `attn_forward_batch` 声明 |
| `cpp/src/attention_forward.cpp` | 抽出 `attn_compress_token`（原第 6 段）、`attn_out_proj`（原 9b/10/11 段）、新增 `sparse_attn_batch`、`attn_forward_batch`、`AttnBatchWorkspace::reserve`、A/B 钩子 |
| `cpp/include/block_forward.hpp` `cpp/src/block_forward.cpp` | `block_forward_pre_moe` 拆成 `block_forward_attn_in` / `block_forward_attn_out` + `make_attn_compress_state`（单独一个提交） |
| `cpp/include/kv_cache.hpp` `cpp/src/kv_cache.cpp` | `save_window` / `restore_window`（整条滑窗的字节快照，仅 A/B 用） |
| `cpp/include/transformer.hpp` `cpp/src/transformer.cpp` | `AttnBatchWorkspace attn_batch_ws_` 成员；`forward_prefill_batch` 改三段式；`DSV41_PF_ATTN_PROF` 逐层分段计时 |
| `docs/S3-BATCHED-ATTENTION.md` | 本文件 |

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `DSV41_ATTN_BATCH=1` | 关 | prefill 的 attention 走批量路径。关着时一行新代码都不执行 |
| `DSV41_AB_ATTN=1` | 关 | 同运行对拍：同一层同一批 token，先按逐 token 路径算一遍参考，恢复状态后再算批量，打印最大绝对差 |
| `DSV41_AB_ATTN_LAYER=<n>` | 0 | 只对拍第 n 层；`-1` = 全部 40 层 |
| `DSV41_PF_ATTN_PROF=1` | 关 | 批量 prefill 逐层打印 attention 8 段耗时（原来只有 decode 有 STAGE_PROF） |

## 设计：批量 attention 怎么保证与逐 token 等价

逐 token 的可见集合 = 「滑窗里位置 ≤ pos 的那些槽」+「压缩 latent 组号 < (pos+1)/ratio」。
批量时一次性写入 n 个位置，n 个 token 的可见集合不同，所以必须显式做因果掩码：

```
kv 表布局：  [0, win)            滑窗快照（本批写入**之前**的内容，按槽号索引）
             [win, win+n)        本批 n 个 token 的 KV（token s 在 win+s）
             [win+n, ...)        压缩 latent（组号 g 在 win+n+g）

t 号 token 的索引行 = 快照去掉最旧的 t+1 条（它们已滑出它的窗口）
                    + win+0 .. win+t（因果掩码：只能看自己及之前的）
                    + 自己的压缩组号（按 (pos+1)/ratio 截断）
```

排列顺序（旧 → 新）与逐 token 路径相同，所以逐位等价是可达的，实测也确实是 0。

三个容易踩的点（都实际踩过）：

1. **必须把写进缓存的 KV 读回来再用**。缓存按 `dtype`（本机 I8）编码，逐 token 路径
   读到的永远是「量化→反量化」后的值。第一版直接用 fp32 缓冲塞进 kv 表，
   每层差 4e-2 量级、40 层逐层放大。
2. **滑窗快照必须在写之前取**。否则快照里混进本批自己的 KV，可见集合就重复了；
   反过来，t 号 token 需要的那条「被本批覆盖的旧槽内容」也只有在快照里才还在。
3. **`compressor_step` 不是幂等的**：它在「组已填满」时会**就地**把 `score_state`
   里的 gate 原值改写成 exp 值，所以同一个 token 再跑一遍拿到的是上次的残值
   （实测同一组 latent 第二遍差 3.72e-1）。正常流程每组只消费一次，无害；
   但对拍必须快照/恢复压缩器状态，否则比的不是同一件事。

## 实测数字

环境：`DSV41_GPUS=0,1 DSV41_TEMP=0 DSV41_MAX_SEQ=512 DSV41_CPU_EXPERTS=0
DSV41_ENABLE_S2=1 DSV41_WARM_UP=1 DSV41_WARM_MAX_GIB=110`，模型取 4 个分片。
机器是全空的（另一套 `dsv41_e2e_test` 已退出，两卡 0 MiB / 0%）。

### n=4

| 配置 | 层均值 | 40 层合计 | attention/层 | core/层 | wo/层 | comp/层 | l2 | argmax |
|---|---|---|---|---|---|---|---|---|
| `ATTN_BATCH=0`（逐 token） | 70.8 ms | 2831 ms | 12.5 ms | 0.99 ms | 9.0 ms | 1.3 ms | 8.0421e2 | 200 |
| `ATTN_BATCH=1`（批量） | 101.2 ms | 4048 ms | 14.5 ms | 1.23 ms | 10.4 ms | 2.1 ms | 1.1849e3 | 20931 |

n=4 时批量**没有变快**，反而慢一点：4 个 token 的注意力核心本来只有 1 ms/层，
批量化省下的「滑窗解一遍而不是 4 遍」（每层 4×256 KB）抵不过多出来的索引构造与
快照拷贝；`wo` 的 9.0 vs 10.4 ms 是同一份代码，属运行间抖动（见「抖动」一节）。

### n=16（目标 n）

| 配置 | 层均值 | 40 层合计 | attention/层 | core/层 | wo/层 | comp/层 | rope/层 | l2 | argmax |
|---|---|---|---|---|---|---|---|---|---|
| `ATTN_BATCH=0` | 295.5 ms | 11821 ms | **70.8 ms** | **12.32 ms** | 42.8 ms | 8.6 ms | 3.2 ms | 1.0222e3 | 2808 |
| `ATTN_BATCH=1` | 204.7 ms | 8190 ms | **49.6 ms** | **9.29 ms** | 34.4 ms | 4.4 ms | 0.5 ms | 1.0575e3 | 2808 |

- attention 合计（40 层）：2832 → 1982 ms，**1.43×**
- 核心：493 → 372 ms（1.33×）
- 压缩段：345 → 176 ms（1.96×，压缩 latent 由每 token 读一遍改成每层读一遍）
- wo：1710 → 1377 ms（1.24×，原因不明，可能只是 GPU 状态不同 —— 这段代码没改）

### A/B 最大绝对差（同运行内，40 层全跑）

```
DSV41_AB_ATTN=1 DSV41_AB_ATTN_LAYER=-1
n=4 ：40 层全部 最大差 0.0000e+00（参考绝对值最大 2.2 ~ 31.7）
n=16：40 层全部 最大差 0.0000e+00
```

要求是 ≤1e-5，实测是**逐位相同**。这个钩子同时校验「可见条目数逐 token 相等」
（滑窗 + 本批 + 压缩），不一致会打 `可见条目数 批量=X 逐token=Y`。

### 跨运行不可比（证据）

同一份二进制、只差 `DSV41_ATTN_BATCH`（只影响 prefill），三次运行的
`[PREFILL-BATCH]` 与「第一个 token（pos=0，纯 decode）的 logits[0]」：

| 运行 | logits[0]（pos=0，不经过新代码） | 预填 l2 | argmax |
|---|---|---|---|
| `ATTN_BATCH=0` n=4 | -8.7299 | 8.0421e2 | 200 |
| `ATTN_BATCH=1` n=4 | -8.7299 | 1.1849e3 | 20931 |
| `ATTN_BATCH=0` n=16 | -8.7861 | 1.0222e3 | 2808 |
| `ATTN_BATCH=1` n=16 | -8.7299 | 1.0575e3 | 2808 |
| `ATTN_BATCH=1`+A/B n=16 | — | 7.9001e2 | 201 |

`logits[0]` 是 pos=0 的 decode 输出，与 `DSV41_ATTN_BATCH` 无关，却在不同运行间
差 5.6e-2 —— 说明这台机器上「同一份二进制跑两次」本身就不逐位一致（怀疑与
专家池/权重常驻集合、GPU 与 CPU 路径选择有关）。所以跨运行的 l2/argmax 差异
不能归因于 S3；**S3 的等价性证据只有上面那张同运行 A/B 表**。

## 遇到的问题与判断依据

### 1. 崩在 VCRUNTIME140 `c0000005`（off 0x1e579）——不是代码 bug，是构建系统

现象：加了 `AttnBatchWorkspace` 成员到 `transformer.hpp` 之后，增量编译出来的
二进制在「4 个 token 的 attention 输入算完」之后必崩，VCRUNTIME（memcpy/memset）。

判断依据：本仓库是本地化 MSVC（`注意: 包含文件:`），ninja 的 depfile 解析认的是
英文前缀 `Note: including file:`。实测：`touch attention_forward.hpp` 之后
`ninja -n dsv41_core` 只重建 13 个目标 —— **全部是 CUDA 的 .cu 和两个 .lib**，
C++ 的 .cpp 一个都不重建。也就是说 **C++ 侧的「头文件→源文件」依赖完全没被跟踪**：
改了 struct 布局，只有 .cpp 自己改了 mtime 的才会重编。

于是 `test_e2e.cpp` 里 `Transformer model;` 用的是旧布局（栈上对象比真实尺寸小），
`transformer.cpp` 按新布局写成员 → 越界踩栈 → memcpy 崩。

解决：**删掉 build 目录全量重编**（83 秒），崩点立刻消失。这条已经写进提交说明，
是这台机器/这套工具链的硬约束：**改任何 .hpp 都必须全量重编**，不能信增量。

### 2. 每层差 4e-2（40 层全错）——I8 量化往返

第一版批量路径把 fp32 的 KV 直接塞进 kv 表，跳过了缓存的 I8 编码/解码。
逐 token 路径读到的永远是「量化→反量化」后的值，于是两边差一个 I8 量化误差。
改成「写完立刻 read_window 读回来」后，所有层变 0.0000e+00。

### 3. 只剩 layer 2 / layer 8 差 5.35e-1 / 1.93e-1 ——对拍夹具的问题

这两层是模型中唯一 `compress_ratio=2` 的 kv_source 层（14/20 是 ratio=1）。
用「三分法」定位：把三样东西分别对拍
（`sparse_attn_batch` vs `sparse_attn` 同表同行 / 我的表 vs 参考核心 / 索引翻译成绝对位置逐条比）

```
sparse_attn_batch vs sparse_attn(同表同行) 0.0000e+00   ← 我的批量核心没问题
sparse_attn(我的表) vs 参考核心            4.4406e+00   ← 差在表/可见集合
位置列表（tok 0..3）：批量 [0 1 -1000] [0 1 2 -1000] ... 与参考完全一致，条数也一致
压缩 latent 参考/我的 最大差：3.7202e-01 (g=0 i=351)
```

最后一行说明「同一个 latent 写两遍不同值」→ 根因是 `compressor_step` 就地改写
`score_state`（见「设计」第 3 点）。这是**夹具**缺陷：参考路径先跑、污染了随后
批量路径的组内状态。加压缩器状态快照/恢复后，40 层全部 0.0000e+00。

结论：**ratio=2 的层本来是错的，但错的是对拍方式，不是批量实现。**
这一点很重要——如果把「A/B 差 5e-1」直接当成实现 bug，会去改一个没问题的
因果掩码。

### 4. 跨运行 logits 不可比（这台机器上）

同一份二进制、同一组环境变量，只差 `DSV41_ATTN_BATCH`（它只影响 prefill），
两次运行里**第一个 token（pos=0，纯 decode，不经过任何新代码）的 logits[0]
就不一样**：`-8.7861` vs `-8.7299`。所以：

- 任务要求的「同运行内对拍」是唯一可靠的判据，跨运行的 l2/argmax 只能看量级
- 本报告里 n=4 的 argmax（200 vs 20931）差异属于这一类，不是 S3 引入的
- 上表每格都是单样本，建议需要更紧的数字时每配置跑 2~3 次取中位

## 没到 ≤200 ms 的原因与下一步

n=16 每层 204.7 ms（attention 49.6 + 其余 ~155）。**attention 已经不是瓶颈**：
- 最大的单项是 `wo`（wo_a 8 组 + wo_b）34.4 ms/层，这段**还没批量化**（仍逐 token 调）。
  权重对 n 个 token 是同一份，改成「一批 n 个 token 共用一次权重读」预计能砍掉
  一半以上：wo_b 是 `Q5_K`，`cuda::gemv_q5k_batched` 现成（S1 已经用它把 wq_b 提速 2×）。
- 核心 9.3 ms/层是纯标量循环（为了让 A/B 逐位对齐，算术次序一点没动）。
  加 AVX2 点积（8 累加器）能再快 2~4×，代价是引入 ~1e-7 的求和次序差，
  届时 A/B 会从 0.0000e+00 变成 1e-7 量级（仍远小于 1e-5 的要求）。
- 其余 ~155 ms/层是 MoE + mhc + norm，S3 管不到。

顺序建议：先做 wo 批量（收益最大、风险最低），再做核心 SIMD。

## 复跑命令

```bash
# 构建（改过 .hpp 必须全量：删 build 目录）
cd /f/DSH工作区/推理引擎-s3/cpp
cmd //c 'cd /d "F:\DSH工作区\推理引擎-s3\cpp" && call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON && cmake --build build --target dsv41_e2e_test'

# n=16 批量 + 同运行对拍（40 层）
DSV41_GPUS=0,1 DSV41_TEMP=0 DSV41_MAX_SEQ=512 DSV41_CPU_EXPERTS=0 \
DSV41_ENABLE_S2=1 DSV41_VERIFY_PREFILL_BATCH=16 DSV41_WARM_UP=1 \
DSV41_WARM_MAX_GIB=110 DSV41_PF_ATTN_PROF=1 \
DSV41_ATTN_BATCH=1 DSV41_AB_ATTN=1 DSV41_AB_ATTN_LAYER=-1 \
build/dsv41_e2e_test.exe <4 个 gguf> --gen 1
```
