# 已实现的模块

## 测试总览

| 测试程序 | 项数 | 说明 |
|---|---|---|
| `dsv41_test` | 148 | 放置、预取、KV、布局 |
| `dsv41_ops_test` | 65 | 算子、MoE、采样、engram、tokenizer 表 |
| `dsv41_load_test` | 31 | 真实 GGUF 分片（需给路径） |
| `dsv41_meta_test` | 24 | 真实 tokenizer + engram（需给路径） |

真实文件测试命令：

```powershell
$tmp = "$env:LOCALAPPDATA\Temp\dsv41build\build"
$e = '<models>\download'
$f = '<download>'

& "$tmp\dsv41_load_test.exe" `
  "$e\DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf" `
  "$e\DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00002-of-00005.gguf" `
  "$f\0a6bcfa43e2f6f8efb3a36cb3a7a8dcd3cb725724170b0c8ca4962a3ee980060" `
  "$f\707c29d72f86ec1639613d12ad8acd30c684dbb91f6fb19bf0bb3cf278901eea" `
  "$f\46ce7e42fa37e5382a0ee1a1dad1e396de195b297eaf9ac2310616ea2e1c9c64"
```

---

## tokenizer

从 GGUF 元数据直接构建，实测：

```
tokens      129,280   （与 config vocab_size 精确一致）
merges      127,741
bos = 0   eos = 1
```

往返测试全部原样还原：

| 输入 | tokens | 解码 |
|---|---|---|
| `Hello` | 1 | `Hello` |
| `hello world` | 3 | `hello world` |
| `你好` | 1 | `你好` |
| `Hello, world!` | 5 | `Hello, world!` |

实现要点：

- **byte-level BPE**：先做 GPT-2 的字节→Unicode 映射，再在字符串层面合并
- **空格映射为 `Ġ`（U+0120）**，不是空格本身。这是 GPT-2 的规则：
  可打印区间从 `!`(0x21) 开始，空格 0x20 落在不可打印区。
  GGUF 的 merges 里出现 `'Ġ t'` 就是这个原因
- **预分词**用手写分类器，不用 `<regex>`：
  `\p{L}` 对 CJK 的判断在各 STL 实现间不一致，会破坏可复现性
- **BPE 合并**每轮重扫找最小 rank，O(n²)。长度上限是预分词片段，
  实测最长几十字符，可接受。正确性优先于速度

**已知局限**：预分词的字符分类是简化版。3 字节 UTF-8 一律视为字母
（覆盖 CJK），4 字节视为非字母。对中日韩 + 英文足够，但对
泰文、阿拉伯文等可能切错。

---

## engram 查表

### 结构（实测）

```
tensor  per_layer_token_embd.weight
shape   (256, 768022850)   IQ4_NL
单行    256 / 32 × 18 = 144 字节

表0   384,006,168 行   51.50 GiB
表1   384,016,682 行   51.50 GiB
合计  768,022,850 行  103.00 GiB
```

### 为什么放内存而不是硬盘

| 事实 | 推论 |
|---|---|
| 单行 144 B | 一次查表开销极小 |
| `compressed_vocab_size` = 99,092 | 99,092 × 144 B ≈ **14 MB** |
| 按行随机访问，无空间局部性 | OS 页缓存（4K 粒度）利用率低 |

所以策略是**行级 LRU 缓存放内存**，盘上只作全量兜底。
14 MB 就能覆盖压缩词表的全部行，远小于 48 GiB 内存。

**不能放显存**：144 B 经 PCIe 传输，开销远超收益；且这是查表不是矩阵乘。

### 实现

`EngramCache`：

- 行粒度 LRU，行数据集中存放在一块平铺 buffer，避免每行一次分配
- 命中时 `splice` 到 LRU 前端，O(1)
- 未命中时从 mmap 直接 `memcpy` 144 字节
- 淘汰时回收槽位到 free list，复用 buffer

**非线程安全**。热路径每 token 查几十次，加锁开销明显；
调用方需单线程访问或外层加锁。

### IQ4_NL 反量化

```
每块 32 权重 / 18 字节
  ggml_half d      2 B
  uint8_t   qs[16] 16 B  （每字节两个 4-bit 索引）
权重 = kvalues_iq4nl[索引] × d
```

16 个 kvalues 是格式的一部分（不像 IQ1_S 的网格是拟合巨表），
已完整实现。实测首行解出 `-0.2751 0.7407 -0.8042 -0.0212`，全部有限。

---

## 基础算子

| 函数 | 说明 |
|---|---|
| `rms_norm` | eps 由调用方传入（V4.1 是 1e-20，比常见模型小几个数量级） |
| `silu` / `swiglu` | SwiGLU = silu(gate) × up |
| `softmax` | 数值稳定版（减最大值） |
| `matvec` | y = W·x，行主序 |
| `rope_inplace` | 只对指定维段施加旋转（V4.1 是 64/512） |
| `yarn_freq` | YaRN 缩放的频率修正 |
| `quantize_i8/i4_blocks` | KV 混合精度量化的行内实现 |

全部单精度、行主序、无 SIMD。**这些是正确性基准**，不是生产路径。

RoPE 实测：`pos=0` 时恒等，非零位置旋转但保持模长。

KV 量化实测误差：int8 < 0.02，int4 < 0.16（32 元素共用一个 fp16 scale）。

---

## MoE 路由

V4.1 的两个非标准设置：

### sqrtsoftplus

```
score = sqrt(softplus(logit))
softplus(x) = log(1 + e^x)
```

数值稳定实现：`max(x,0) + log1p(exp(-|x|))`。
实测 `±1000` 都返回有限值。

### noaux_tc

不用辅助损失做负载均衡，改用**可学习偏置**：

```
s  = sqrtsoftplus(logit)
s' = s + bias        ← 仅用于选 top-k
top-6 by s'
权重 = s[选中] / sum     ← 用 s，不用 s'
再乘 routed_scaling_factor (1.5)
```

实测验证：给专家 100 加 `bias=100` 后它被选中，但权重只有高分组
（logit=5）的 **37%**（理论值 `sqrtsoftplus(0)/sqrtsoftplus(5) = 0.372`）。
证明偏置确实不参与权重计算。

**共享专家**：`n_shared_experts=1`，不经过路由，每个 token 必执行。
调用方要额外加上它。

---

## 采样

官方推荐 `temperature=1.0, top_p=1.0`（即基本不采样）。

实现覆盖：temperature、top_k、top_p、repetition_penalty。

**RNG 用 xorshift64\* 自带实现**，不用 `std::` 分布器——
后者在不同 STL 实现间结果不同，会让复现不可能。

实测：`temp=0` 和 `top_k=1` 都能稳定返回 argmax；
均匀分布下 5 个 token 各出现约 1000 次（5000 次采样）。

---

## CUDA 状态

**代码已写完，无法编译。**

`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` 的问题：

| 项 | 状态 |
|---|---|
| `bin\x64\*.dll` | ✅ 24 个，完整 |
| `lib\x64\cudart*.lib` | ✅ 完整 |
| `include\crt\` | ❌ **不存在** |
| `include\*.h` | ⚠️ 15 个是**转发壳**，实体在 `crt\` 下但缺失 |

缺失的 15 个实体：`cuda_runtime.h`、`cuda_runtime_api.h`、
`driver_types.h`、`vector_types.h`、`host_config.h` 等。

这是安装包解压不完整。**必须重装**，无法用代码绕过——
这些头文件含全部 API 声明与内部宏，不是几行能补的。

重装后验证：

```powershell
Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\include\crt\cuda_runtime.h"
(Get-Item "...\include\crt\cuda_runtime.h").Length   # 应为几十 KB
```

---

## 尚未实现

按依赖顺序：

| 模块 | 估行 | 阻塞 |
|---|---|---|
| MLA 注意力前向 | ~800 | **需 V4.1 技术报告**：KV 压缩、indexer、candidate 三层稀疏机制 |
| 分层搬运调度器 | ~600 | 需 CUDA 可用才能验证异步 PCIe |
| 前向主循环 | ~400 | 依赖上面两项 |

MLA 是最大未知数。config 里有 `compress_ratios`、`index_topk: 512`、
`kv_source_layer_ids`、`candidate_topk_blocks`、`candidate_block_size`
一整套字段，但**没有公开的算法描述**，只能从字段名反推。风险很高。
