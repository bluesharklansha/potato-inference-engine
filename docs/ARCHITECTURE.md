# DeepSeek-V4.1-Flash 架构真相（基于官方参考实现）

来源：`deepseek-ai/DeepSeek-V4.1-Flash` 仓库的 `inference/model.py`（61 KB）
与 `inference/config.json`。已下载到 `<models>\docs\reference\`。

**这份文档纠正了之前从 config.json 字段名反推的所有猜测。**

---

## 1. 这不是标准 Transformer

模型卡原文：

> DeepSeek-V4.1-Flash adopts a **Causal Encoder-Decoder (CED)** architecture:
> a 40-layer Transformer organized as a **20-layer causal encoder followed by a 20-layer decoder**.

### ★ 更正：我最初误读了这句话

我一开始按字面理解成「两层堆栈、解码器 KV 从编码器最后一层投影」。
**读了官方 `inference/model.py` 后确认：代码里没有这种显式分层。**

真实的 `Transformer.forward`：

```python
h = self.embed(input_ids)                        # [b, s, dim]
h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1) # [b, s, 4, dim]  扩成 4 条
pre_mix = make_identity_pre_mix(h, self.hc_mult) # one-hot，不是平均
for i, layer in enumerate(self.layers):          # 40 个平铺 Block，无编解码之分
    if layer.engram is not None:
        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)
    if i in self.target_layer_ids:               # MTP 抽头，读的是 attention 的输入
        main_hiddens.append(h.mean(dim=2))
    h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
h = layer.hc_pre(h, pre_mix)                     # 折叠回单条
logits = self.head(self.norm(h))
```

**「编码器/解码器」的实际机制是 CSA2 的层间共享，不是两层堆栈。**

`SharedAttentionRuntime` 只存四个槽位，源层写、消费层读：

| 槽位 | 生产者 | 消费者 |
|---|---|---|
| `compress_kv` | `kv_source_layers` = [2, 8, 14, 20] | 所有 ratio>0 的层 |
| `index_k` | 同上 | 同上 |
| `topk_idxs` | `index_source_layers` = [2,8,14,20,24,28,32,36] | 中间层复用 |
| `candidates` | `candidate_source_layer` = 20 | layer > 20 的层 |

官方注释：

> Layers run in order and every source writes before its consumers read,
> so one slot each is enough and nothing needs resetting between forwards.

所以 2/8/14/20 这些「源层」生产压缩 KV 与索引，其余层复用——
**这才是「解码器不需要每层自己算 KV」的真实实现。**

这也解释了模型卡的「8B prefill / 16B decode」：prefill 和 decode 走的层角色并非完全相同。

---

## 2. Compressed Sparse Attention 2 (CSA2)

每个注意力层被赋予**三种静态模式之一**：Full / Reindex / Reuse。

### compress_ratios（43 项，不是 40）

```python
compress_ratios = [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                   1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                   0, 0, 0]
```

- 层 0-1：`ratio=0` —— **纯滑窗，不压缩**，用基础 `rope_theta=10000`
- 层 2-19：`ratio=2` —— 每 2 个 token 压成 1 个 KV latent
- 层 20-39：`ratio=1` —— 每 token 一个，**纯投影不池化**
- 层 40-42：对应 3 个 MTP 层

`ratio > 0` 时用 `compress_rope_theta=160000` 并启用 YaRN。

### 滑窗（window_size = 128）

所有层都有滑动窗口，`_window_kv()` 实现：

```python
kv = self.kv_norm(self.wkv(x))            # 投影到 head_dim
apply_rotary_emb(kv[..., -64:], freqs)    # 只有尾部 64 维旋转
act_quant(kv, fp8_block_size, ...)        # 整个 post-RoPE 向量量化到 fp8
```

解码时用**环形缓冲**：`window_kv_cache[start_pos % win] = kv`。

### Compressor（ratio > 1 时）

```python
kv    = wkv(x)      # fp32
score = wgate(x)    # fp32，学习出的门控
kv_pooled = (kv * score.softmax(dim=group)).sum(dim=group)   # 组内 softmax 加权池化
latent = norm(kv_pooled)
```

**注意：返回的是 RoPE 之前的 latent**，因为 indexer 需要未旋转形式，
Attention 之后再旋转。

解码时只有 `(start_pos+1) % ratio == 0` 才产出一个 latent，
其余步把部分组存在 `kv_state`/`score_state` 里。

### Indexer（稀疏 Top-K 索引）

`index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]` 这 8 层跑自己的 indexer，
其余层**复用**源层发布的结果（`shared_attn.topk_idxs`）。

模型卡：

> In the decoder, a **Hierarchical Sparse Indexer** further restricts later indexing layers to a
> candidate pool constructed by the first **Full Mode** layer, bounding deeper indexer cost
> independently of context length.

`candidate_source_layer = 20`，`candidate_topk_blocks = 2048`，`candidate_block_size = 8`。
即：以第 20 层选出的 2048 个块（每块 8 个 token）为候选池，深层 indexer 只在池内选。

### KV 缓存大小

模型卡：

> Combined with **FP4 main KV caching (E2M1 format, one E4M3 scale per 16 channels)**,
> these designs reduce the global KV cache footprint to **890 bytes per token**
> — roughly 1/4 of DeepSeek-V4-Flash.

**890 B/token 是关键数字**。1M 上下文 = 890 MB。

> SWA Bounded Replay reconstructs missing SWA KV states by replaying only the most recent
> `n_win` tokens, avoiding the need to persist SWA KV to SSD, reducing the persistent KV cache
> footprint to roughly **1/8** of DeepSeek-V4-Flash.

---

## 3. Hyper-Connections (mHC)

`hc_mult = 4`。残差流不是一条，而是**并行的 4 条副本**。

```
残差流形状：[batch, seq, 4, dim]
```

每个 Block 里，Attention 和 FFN 各自夹在 `hc_pre` 和 `hc_post` 之间：

```python
residual = x
attn_pre, attn_post, attn_comb = self.hc_mixes(x, hc_attn_fn, hc_attn_scale, hc_attn_base)
x = self.hc_pre(x, pre_mix)        # [b,s,4,d] x [b,s,4] -> [b,s,d]  折叠成一条
x = self.attn_norm(x)
x = self.attn(x, start_pos, ...)
x = self.hc_post(x, residual, attn_post, attn_comb)   # 展开回 4 条并混合残差
# FFN 同理
```

**系数的使用时序很反直觉**（源码注释明确说明）：

> The coefficients a sublayer computes are used by the *next* one

也就是说：attention 算出的 `attn_pre` 给 **FFN 用**，FFN 算出的 `ffn_pre` 返回给**下一层用**。

### hc_mixes 的计算

```python
x = x.flatten(2)                                    # [b,s,4*d]
rsqrt = torch.rsqrt(x.square().mean(-1) + norm_eps)
mixes = F.linear(x, hc_fn) * rsqrt                   # 一次投影出全部系数
pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, 20, 1e-6)
```

`mix_hc = (2 + hc_mult) * hc_mult = 24`，即一次投影出 24 个数：
- `pre`：4 个（折叠权重）
- `post`：4 个（展开权重）
- `comb`：16 个（4×4 残差混合矩阵）

`comb` 经 **Sinkhorn 20 次迭代**做成双随机矩阵。

**这是 V4.1 最容易被忽略的部分**——如果只按标准 Transformer 写，输出会完全错误。

---

## 4. MoE 路由（与我的实现有偏差）

官方 Gate：

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp   # ← 我漏了 gate_temp
scores = F.softplus(scores).sqrt()                                 # sqrtsoftplus
bias = self.bias  # 图像 span 用 bias_vl
indices = (scores + bias).topk(self.topk, dim=-1)[1]               # 偏置只影响选择
weights = scores.gather(1, indices)                                # 权重用原始 score
if self.norm_topk_prob and self.topk > 1:
    weights /= weights.sum(-1, keepdim=True) + 1e-20               # 注意是 1e-20，不是 norm_eps
weights *= self.route_scale                                        # 1.5
```

**我的 `moe.cpp` 缺 `/ gate_temp`。** config 里没有 `gate_temp` 字段，
可能默认 1.0，但代码里明确除了，需要从权重或默认值确认。

另外：
- 归一化的分母加的是 **`1e-20`**，不是 `norm_eps`。源码注释：`# not norm_eps, matches training`
- 有 **`bias_vl`**：图像 span 内的 token 用另一套偏置（训练时 `noaux_tc_for_vl`）

### Expert 结构

```python
class Expert:
    def forward(self, x, weights=None):
        # SwiGLU with clamp
```

`swiglu_limit = 10.0` —— SwiGLU 的 gate 值要 clamp 到 10.0。
这也解释了 GGUF 元数据里的 `deepseek41.swiglu_clamp_exp = [10.0] * 40`。

---

## 5. Engram

`engram_layer_ids = [1, 14]` —— 只有第 1 和第 14 层有 Engram。

```python
class Engram:
    def forward(self, x, hash_ids, token_mask=None):
```

访问方式是**基于 token 的哈希查表**，不是简单的位置索引。
`engram_compressed_vocab_size = 99092`，`engram_vocab_size` = 16,000,000。

模型卡：Engram 是 **196B 参数**的「条件记忆」，稀疏访问。

---

## 6. DSpark 投机解码

`n_mtp_layers = 3`，`dspark_block_size = 5`，目标是层 37/38/39。

组件：
- `DSparkAttention`（继承 Attention，额外接 `main_x`）
- `DSparkMarkovHead`（`markov_rank = 256`）
- `DSparkConfidenceHead`（置信度调度）

> DSpark speculative decoding (semi-autoregressive draft generation with **confidence-scheduled
> verification**)

---

## 7. 对我已写代码的影响

| 模块 | 状态 | 需修内容 |
|---|---|---|
| `moe.cpp` | ✅ 已修 | 补 `/ gate_temp`；归一化改用 1e-20；`bias_vl` 未实现（多模态用） |
| `ops.cpp` 的 `swiglu` | ✅ 已修 | 加 `swiglu_limit=10.0` 参数 |
| `ops.cpp` 的 `rope_inplace` | ⚠️ 部分 | 实际只旋转尾部 64 维，调用方需正确传 `rot_dim` |
| engram | ⚠️ 需重写 | 实际是 **hash 查表**，不是简单行索引 |
| 完整前向 | ❌ 未实现 | 需要 CED + mHC + CSA2 三层结构 |

### 已修正并加了测试的两处

1. **gate_temp**（`moe.cpp`）
   - 官方：`scores = linear(x, w) / gate_temp`，我之前漏了
   - `config.json` 没这个字段，`inference/config.json` 也没有，
     推断 `ModelArgs` 默认 1.0。代码按 1.0 处理并留成可配
   - 测试：用 `logits = [9,7,5,3,1,-1]` 这种**有区分度**的数据，
     验证 `temp=2` 确实压缩分布（最大权重变小、最低权重变大）

2. **swiglu clamp**（`ops.cpp`）
   - 官方 `swiglu_limit = 10.0`，gate 先 clamp 再 silu
   - 测试：`gate=20` 必须等价于 `gate=10`；`gate=5` 不受影响

### 一个测试设计的教训

第一次写 `gate_temp` 测试时，用了 6 个**相同**的高分 logit（都是 5.0）。
归一化后每个都是 1/6，与 temp 无关——测试必然失败且看不出原因。

改成有区分度的数据后才有效。这类"测试用例本身没有区分度"的问题
在数值代码里很常见，写测试时要先手算一下预期差异。

---

## 8. 工作量重新评估

之前估「MLA 前向 800 行」是严重低估。实际需要：

| 模块 | 估行 | 说明 |
|---|---|---|
| mHC（Hyper-Connections） | ~400 | `hc_mixes` + Sinkhorn 20 次迭代 + pre/post |
| CSA2 注意力 | ~1200 | 滑窗环形缓冲 + Compressor + Indexer + candidate 池 + fp4 KV |
| CED 编码器-解码器 | ~300 | 20+20 分层，解码器 KV 从编码器投影 |
| Engram（hash 查表） | ~400 | 需要还原哈希算法 |
| MoE 修正 | ~100 | gate_temp、bias_vl、clamp |
| DSpark | ~600 | 3 个 MTP 层 + Markov head + 置信度调度 |
| **合计** | **~3000** | 不含已完成的加载器与算子 |

**结论：这不是「跑通一个 MoE 模型」的量级，是要复现一个新颖架构。**

---

## 9. 建议的推进顺序

1. **先跑通官方 Python 实现**（`inference/` 目录已下载完整）
   - 验证能否加载 GGUF 权重（官方给的是 safetensors，GGUF 需要转换或另找路径）
   - 拿到参考输出作为对拍基准
2. **按 CED 结构重写前向**，从 mHC 开始（它最简单且影响全局）
3. **CSA2 分步实现**：先 ratio=0 的纯滑窗层（层 0-1），再 ratio=2，再 ratio=1
4. **最后接 DSpark**

**但前提是 CUDA 能用。** 当前 CUDA 安装残缺，子 agent 正在处理。
