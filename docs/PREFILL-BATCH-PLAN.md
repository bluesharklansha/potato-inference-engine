# 批量 prefill（S1/S2 落地）设计与进度

> 状态：S2 已完成并验证；S1 内核与 block 拆分已完成；**卡在 Transformer 的单 token 状态**。
> 这份文档记录已做的事、验过的数、以及下一步的确切改法。

## 已完成

### S1 内核层（`gemv_qk_xb.cu` / `gemv_q8_xb.cu`）

`gemv_q5k_batched` / `gemv_q8_0_batched`：一批 n_tok 个 token 共用同一份权重，
权重流量降为 1/T（T=4）。grid.y 走 token 分块，累加次序与单 token 版一致。

验证（`tools/diag_xb_verify.cpp`，覆盖 attention 全部 5 个真实形状）：

| 形状 | 类型 | 正确性 | 吞吐 | 加速 |
|---|---|---|---|---|
| q_b 32768×1280 | Q5_K | 逐位一致 | 94.1 → 195.0 GB/s | 2.07× |
| output_a 4096×1024 | Q5_K | 逐位一致 | 84.9 → 174.8 GB/s | 2.04× |
| output_b 5120×8192 | Q5_K | 逐位一致 | 108.3 → 219.9 GB/s | 2.02× |
| q_a 1280×5120 | Q8_0 | 相对 2.05e-07 | 66.3 → 148.5 GB/s | 2.22× |
| kv 512×5120 | Q8_0 | 相对 1.35e-07 | 83.4 → 115.5 GB/s | 1.34× |

Q5_K 逐位一致；Q8_0 因「4 块展开 vs 尾巴轮转」的累加次序和单 token 版不同，
有 ~2e-7 相对误差（远小于 Q8_0 自身量化误差）。工具里 Q5_K 用 0 容差、
Q8_0 用 1e-6 相对容差。

**踩过的坑**：第一版验证工具用随机字节填权重，`d` 是 half-float，随机字节会变成
NaN/Inf，`Inf*0` 产生不同 NaN payload，`memcmp` 判不等 —— 那是测试无效。
必须把 scale 字段写成合法 half 值。

### S2 并集调度（`moe_union.hpp/.cpp`）

`build_union_plan`：把「n 个 token 各选 k 个专家」归并成「每个专家 + 用它的一批
(token, 路由权重)」。派任务机制不变，只是任务内容变宽。

流量比实测（384 专家 / 每 token 选 6，`tools/diag_union_sim.cpp`）：

| n_tok | 总选择 | 并集专家 | 流量比 | 只被 1 个 token 用的占比 |
|---|---|---|---|---|
| 4 | 24 | 22 | 0.917 | 91% |
| 16 | 96 | 84 | 0.875 | 88% |
| 32 | 192 | 155 | 0.807 | 79% |
| 64 | 384 | 239 | 0.622 | 56% |
| 128 | 768 | 325 | 0.423 | 30% |

「只被 1 个 token 用」占比很高 —— 说明 **x-batched 对单个专家基本无效，
S2 的收益 100% 来自「少读几遍权重」**。

### S2 执行器

* `ExpertStream::forward_multi_x` —— 一个专家 × 一批 token，全 device 指针，
  权重只 acquire 一次
* `moe_forward_batch` —— 逐 token 路由 → 并集 → 逐任务 `forward_multi_x`
  → 下载 → 逐 token 加共享专家

验证（`tools/diag_multi_x_verify.cpp`，真实权重 + 真实常驻池 + 真实 ExpertStream）：

```
forward_multi_x      n_tok=1: 9.83e-08   n_tok=4: 9.25e-08
moe_forward_batch    n_tok=1: 2.58e-08   n=2: 8.19e-08   n=4: 1.28e-07
```

**踩过的坑**：

1. `forward_multi_x` 里把 `n_tok`（本任务用的 token 数）误当批大小，
   于是 `tok[i] >= n_tok` 误判越界 —— 某专家只被 1 个 token 用到，
   但那个 token 在批里可能是第 5 个。改成只查负数。
2. `d_act_` 只在 `forward()` 的 GPU 路径里分配，走 CPU 回退时是 null，
   于是 `forward_multi_x` 里 swiglu 拿到空指针（`invalid argument`）。
   改成该路径自己懒分配 `d_g_/d_y_/d_act_/d_out_`。

### S1 接线第一步：`block_forward_token` 拆分

拆成 `block_forward_pre_moe`（到 ffn_norm 为止，输出 `ws->norm_out`）+
`block_forward_post_moe`（消费 `ws->sub_out`，做 hc_post）+ 原函数拼回去。

**数值不变已验证**：e2e top-5 logits 与拆分前逐位相同：
`223→14.3247  50→11.0973  7241→10.8085  380→10.5922`

## 尚未完成

### 卡点：`Transformer` 只有一份单 token 状态

`transformer.hpp` 里这些是单份成员：

```
std::vector<float> stream_;        // [hc_mult, dim]
std::vector<float> pre_mix_;       // [hc_mult]
std::vector<BlockWorkspace> block_workspaces_;   // 每层一个
LayerKvCache 相关状态（按 pos 写）
```

批量 prefill 需要「n 个 token 各自一份」，然后每层：

```cpp
// 1. 逐 token 前半段（含 engram 注入、attn、ffn_norm）
for (int32_t t = 0; t < n; ++t)
    block_forward_pre_moe(w, p, stream[t], pre_mix, pre_mix_out[t],
                          pos0 + t, cache, &bws[t][l], err);
// 2. 一批 MoE
for (int32_t t = 0; t < n; ++t) memcpy(moe_in + t*dim, bws[t][l].norm_out, dim*4);
moe_forward_batch(w.ffn, p.ffn, moe_in, dim, n, &shared_moe_ws, moe_out, dim, err);
for (int32_t t = 0; t < n; ++t) memcpy(bws[t][l].sub_out, moe_out + t*dim, dim*4);
// 3. 逐 token 后半段
for (int32_t t = 0; t < n; ++t)
    block_forward_post_moe(w, p, stream[t], pre_mix, pre_mix_out[t],
                           pos0 + t, cache, &bws[t][l], err);
```

所以需要：

1. 新增一个 `PrefillBatchState`，持有 n 份 `stream_` / `pre_mix_out` /
   `BlockWorkspace[]`（每 token 每层一个 → n×40 个 BlockWorkspace，注意内存）
2. `Transformer::forward_prefill_batch(const int32_t* tokens, int32_t n,
   float* logits_last, std::string* err)`
3. 验收：与 n 次 `forward_token` 对拍 **logits**（不是 token 序列，见下）

### 已知的验收陷阱

**`temp=0` 下生成的 token 序列每次不同** —— 同一份二进制连跑三次得到三组完全
不同的 token，而 logits 是逐位稳定的。所以：

* 验收只能比 **logits**，不能比生成的 token 序列
* 这个随机性本身是个待查的 bug（怀疑采样器在 top-1 并列或重复惩罚上引入了随机性）

### 预期收益

```
S2（n=64）：专家流量 ×0.622，专家占 prefill 70%、其中 79% 是传输 → 省 ~21%
S2（n=128）→ 省 ~33%
S1 再接上：attention 210 → ~70 ms，再省 ~13%
合计约 1.5~1.9×（prefill 1090 → 600~720 ms/token）
```

## 复跑命令

```bash
# 内核验证（不需要模型）
build/diag_xb_verify.exe 4

# 并集调度单测 + 仿真（不需要模型）
build/diag_union_sim.exe

# S2 数值验证（需要模型）
build/diag_multi_x_verify.exe <part1..part5.gguf>

# 端到端
build/dsv41_e2e_test.exe <part1..part5.gguf> --gen 8
```

---

## 2026-11-29 夜间：批量 prefill 在干净 HEAD 上就坏

这轮本想把已验证的 x-batched 内核接进 attention 投影拿 S1 收益，结果卡在
**`forward_prefill_batch` 本身在 `c443740`（干净树）上就不work**。两次失败的
实验代码已全部 `git checkout` 撤回，树是干净的。

### 现象：两种失败形态，都不是我的改动引起的

用 `tools/gpu_watch.sh`（本轮新增，见下）套着跑，同一份二进制：

| 配置 | 显存 | 利用率 | 温度 | 风扇 | 结果 |
|---|---|---|---|---|---|
| nb=4 | 13523 MiB（各 82%） | **0%** | 34°C | 36% | 244 秒无输出 → **无负载但吃显存** |
| nb=8 | ~15950 MiB（97%） | 75~81% | 56°C | 37% | **跑了 3158 秒（52 分钟）零输出** |

* nb=4 是「占着显存不干活」——三个负载指标全低
* nb=8 是「真在算但永不前进」——GPU 一直热、利用率一直高，却连一行
  `PREFILL-BATCH` 都没打出来
* **两张卡不对称**：一张高温高利用率，另一张 0% 利用率但显存 97%。
  用户也独立观察到「一张卡疑似空转、一张卡无负载」。

关键推论：上一轮「S1 接线导致崩溃」的判断是**错的** —— 当时 `DSV41_NO_S1_BATCH=1`
（等价 HEAD 行为）同样崩，我误把预先存在的卡死归因到了新代码。

### 待查优先级（明天从这里开始）

1. **`forward_prefill_batch` 为什么在干净 HEAD 上跑不出结果** —— 挡在所有
   prefill 实验前面，必须先通。
2. **两张卡的负载为何不对称** —— 怀疑两卡专家分片下，卡 0 只挂权重不接任务；
   也可能是 `moe_forward_batch` 里 `cudaSetDevice` 之后流仍指向另一张卡。
3. 通了以后再量 nb=4/8 的基线，然后才谈 S1 收益。

### S1 接线读代码读出来的硬错误（本轮定位，未提交）

`attn_forward_token` 的输入不是 layer stream，而是：

```
x = rms_norm(hc_pre(stream, pre_mix), attn_norm, dim)      # block_forward.cpp:256 -> 261 -> 299
```

上一轮我把 `st[t]`（原始 stream，长度 `hc_mult × dim` = 20480）当成 GEMV 输入
上传了：**既没做 hc_pre 也没做 rms_norm，长度还是 4 倍**。而形状检查
`nc_a == dim`（5120 == 5120）照样通过，所以没拦住。

正确设计是三级拆分，与 MoE 三段式同构：

```
A) 逐 token: sub_in = hc_pre(stream, pre_mix)
             norm_out = rms_norm(sub_in, attn_norm)        # 便宜，幂等
B) 批量   : qr_all[n][1280]  = wq_a · X     (Q8_0 batched)
            q_all [n][32768] = wq_b · qr_all (Q5_K batched)
            kv_all[n][512]   = wkv  · X     (Q8_0 batched)
C) 逐 token: attn_forward_token 用 pre_qr/pre_q/pre_kv 跳过三次 GEMV
```

A 必须在 B 之前，因为 `norm_out` 是在 `pre_moe` 内部算出来的 —— 必须先在
批量路径「预演」一遍。这一级拆分是本轮漏掉的关键。

### 本轮新增工具

```bash
tools/gpu_watch.sh --log /tmp/run.log -- <命令...>   # 卡死检测，只告警不杀进程
tools/gpu_watch.sh --status                          # 一次性体检
tools/gpu_holders.sh                                 # 查显存被谁占
```

判定口径：**显存 ≥ 75% 且 util/temp/fan 三个负载指标全低并持续 N 秒**。
只看 utilization 会误判，所以用物理后果交叉验证（温度 ≥50°C 或风扇 ≥50%
都算「真在算」）。
