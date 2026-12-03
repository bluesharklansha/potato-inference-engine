# 新实现模块（基于官方参考实现）

来源：`deepseek-ai/DeepSeek-V4.1-Flash` 仓库的 `inference/` 目录，
已下载到 `E:\dsv41\docs\reference\`。

## 测试总览

| 程序 | 项数 | 说明 |
|---|---|---|
| `dsv41_test` | 148 | 放置、预取、KV、布局 |
| `dsv41_ops_test` | 70 | 算子、MoE、采样、engram 缓存 |
| `dsv41_mhc_test` | 89 | Hyper-Connections |
| `dsv41_csa_test` | 136 | CSA2 稀疏注意力 |
| `dsv41_engram_test` | 121 | engram 哈希（真实 GGUF） |
| `dsv41_load_test` | 31 | 真实分片加载 |
| `dsv41_meta_test` | 24 | 真实 tokenizer + engram |

**合计 619 项，全部通过。**

---

## 1. Hyper-Connections（mHC）

`cpp/include/mhc.hpp` + `src/mhc.cpp`

### 为什么要单独实现

V4.1 的残差流不是一条，而是 **4 条并行副本**（`hc_mult=4`）。
如果按标准 Transformer 写，输出会完全错误。

### 三个系数

一次投影出 `(2+hc)*hc = 24` 个数，切成三组：

```
pre[j]  = sigmoid(mixes[j]      * scale[0] + base[j])       + eps
post[j] = 2 * sigmoid(mixes[j+hc] * scale[1] + base[j+hc])
comb[j][k] = mixes[j*hc+k+2*hc] * scale[2] + base[...]
```

`comb` 再做 **Sinkhorn 20 次迭代**：

1. 按行 softmax
2. `+ eps`
3. 按列归一化
4. `(iters-1)` 轮「行归一 → 列归一」

结果近似双随机矩阵（因为每步加 eps，行和列和都是 `0.999999` 而非精确 1）。

### 时序陷阱

源码注释明确写：

> The coefficients a sublayer computes are used by the *next* one.

即 **attention 算出的 pre 给 FFN 用**，FFN 算出的 pre 返回给下一层。
这个顺序如果搞反，数值会全错。

### 验证方式

期望值由 `mhc_ref.py` 生成（纯 Python 复刻 `kernel.py:413-465`），
不是把 C++ 输出抄回来。

Sinkhorn 对浮点顺序敏感，89 项全部逐位吻合（容差 1e-6）。

---

## 2. CSA2 稀疏注意力

`cpp/include/csa2.hpp` + `src/csa2.cpp`

### 结构

每层按 `compress_ratios[layer_id]` 静态决定模式：

| ratio | 层 | 行为 |
|---|---|---|
| 0 | 0-1 | 纯滑窗，不压缩 |
| 2 | 2-19 | 每 2 token 池化成 1 个 latent |
| 1 | 20-39 | 每 token 一个，纯投影不池化 |

### 四个容易写错的点

1. **`attn_sink` 加在 softmax 的分母上**
   ```
   sum_exp[h] += exp(attn_sink[h] - scores_max[h])
   ```

2. **用 `-1e30` 而非 `-inf` 作为分数下界**
   否则全 `-1` 索引的行会算出 `exp(-inf - (-inf)) = NaN`。
   用有限下界时这类行输出全零，与训练 kernel 约定一致。

3. **Compressor 返回 RoPE 之前的 latent**
   因为 Indexer 需要未旋转形式，Attention 之后才旋转。

4. **latent 代表其组的第一个 token**
   所以第 j 组的位置是 `j * ratio`。

### 两级稀疏索引

```
第一级 select_candidate_blocks
  第 20 层选出 2048 个块（每块 8 token）作为候选池
  ★ 最新那个未填满的块强制保留（置 +inf）
    否则它会被更早的完整块压过

第二级 Indexer
  其余 index 层在自己的权重下只在池内打分
  score = relu(dot(q, k)) * weights   ← relu 在乘权重之前
```

### 验证方式

136 项，包括：
- 候选块掩码逐位比对
- `sparse_attn` 输出与 Python 参考在 1e-4 内一致
- 全无效索引时输出全零且无 NaN
- 滑窗环形缓冲的索引顺序（prefill 与 decode 两种）
- Indexer 的 relu 位置与 offset 语义

---

## 3. Engram n-gram 哈希

`cpp/include/engram_hash.hpp` + `src/engram_hash.cpp`

### 关键决策：不重算，直接读 GGUF

官方 `engram.py` 用两套算法生成参数：

```python
multipliers = np.random.default_rng(10007 * layer_id).integers(...)
primes = sympy.isprime 搜索
```

在 C++ 里复现 **numpy 的 PCG64 RNG** 和 **sympy 的质数搜索**既没必要也容易错。

**GGUF 已经把结果存下来了**：

```
deepseek41.engram.token_map          129280 项
deepseek41.ple.layer_multipliers     [layer][ngram]
deepseek41.ple.head_offsets          [layer][ngram-1][heads] 扁平
deepseek41.ple.head_vocab_sizes      同上，是质数模数
```

直接用。

### 哈希算法

```
tokens = [t[pos], t[pos-1], t[pos-2], t[pos-3]]   （越界或 DEAD 填 pad_id）
rolling = tokens[0] * mult[0]
for i in 1..3:
    rolling ^= tokens[i] * mult[i]
    hashes.append(rolling % primes[i-1])     ← 索引是 i-1
return hashes + offsets                       ← 每 (ngram, head) 独立桶区
```

一个位置产出 `(4-1) * 8 = 24` 个行号。

### 阻断语义（我一开始理解错了）

`blocked = blocked | (pos < shift) | (src == DEAD)`

`shift=0` 时 `pos < 0` 恒假，**所以 shift=0 的 token 永不被阻断**。

含义：`pos=0` 时 tokens = `[qt[0], pad, pad, pad]`，
**哈希依赖 `qt[0]` 的内容**，不是全 pad。我之前写测试断言错了。

### 验证

121 项，用真实 GGUF：

| 检查 | 结果 |
|---|---|
| token_map 映射 | `100→74`、`1000→604`、`129279→99091` 全部匹配 |
| layer 1 的 24 个哈希 | pos 0-3 逐位吻合 Python 参考 |
| 层内桶区不重叠 | 24 段 offset 单调递增 |
| 行号范围 | layer1 在 `[0, 384006168)`，layer14 在 `[384006168, 768022850)` |

---

## 4. 修正的两个既有偏差

### MoE 的 gate_temp

官方：`scores = linear(x, w) / gate_temp`

我原来漏了这一步。`config.json` 没有这个字段，
`inference/config.json` 也没有，推断 `ModelArgs` 默认 1.0。
代码按 1.0 处理并留成可配参数。

### SwiGLU 的 clamp

官方 `swiglu_limit = 10.0`，gate 先 clamp 再 silu。
GGUF 元数据里对应 `deepseek41.swiglu_clamp_exp = [10.0] * 40`。

### 归一化分母用 1e-20

官方源码注释：`# not norm_eps, matches training`
我之前用的是 `sum > 0` 判断，已改为 `sum + 1e-20`。

---

## 测试设计的两次教训

1. **gate_temp 测试用了 6 个相同 logit**
   归一化后各占 1/6，与 temp 无关，测不出任何差异。
   必须用 `[9,7,5,3,1,-1]` 这种有区分度的数据。

2. **engram 测试第一版是自己复刻一份 logic 来对拍**
   这是自欺——两段相同代码互相一致，不验证任何东西。
   改为必须走真实的 `EngramHasher::build`。

---

## 仍未实现

| 模块 | 估行 | 阻塞 |
|---|---|---|
| CED 编解码结构 | ~300 | 解码器 KV 从编码器投影的具体方式需确认 |
| DSpark 投机解码 | ~600 | 3 个 MTP 层 + Markov head + 置信度调度 |
| 前向主循环 | ~400 | 依赖上面两项 |
| 分层搬运调度器 | ~600 | 需 CUDA 可用 |
