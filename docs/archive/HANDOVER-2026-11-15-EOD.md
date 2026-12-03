# 2026-11-15 收尾交接

> 本文是断电/关机前的状态快照。前一份是 `ALIGN-2026-11-15.md`（含 RT Core 两轮评估、
> NLL 归因、环境陷阱的完整细节），本文只记「现在在哪、下一步做什么」。

---

## 一、硬件状态：**卡 1 挂了**

```
nvidia-smi -L
  GPU 0: NVIDIA CMP 40HX
  GPU1: 0000:04:00.0: GPU is lost.  Reboot the system to recover this GPU
```

断电后卡 1 对驱动不响应。设备管理器里两张都是 `OK`（驱动加载了），
但 PCIe `04:00.0` 完全不回话。**暖重启和 `pnputil /scan-devices` 都没用**
（后者还需要管理员，当前会话不是）。

**待用户处理（按顺序）**：
1. **彻底断电**：关机 → 拔电源线 → 等 30 秒 → 插回 → 开机
   （暖重启不复位 PCIe 链路状态，这一步是关键）
2. 检查卡 1 的供电线
3. **若用了 PCIe 延长线（riser），换一条** —— 矿卡上这是这类故障的头号原因
4. 互换插槽，判断是卡坏还是槽坏

**单卡下的影响**：卡 0 有 8192 MiB、约 7880 MiB 空闲。
`GpuWeightStore` 占 6.8 GiB 后只剩约 1 GiB → 常驻池从 **1584 槽（528 专家）缩到约 250 槽（83 专家）**，
速度会明显下降。**这不是代码回归。**

**另外发现一个不一致（不影响使用，记录备查）**：
设备管理器把两张卡识别成 **RTX 2070**（`PCI\VEN_10DE&DEV_1F0B`，TU106），
而 `nvidia-smi` 报 **CMP 40HX**。像是矿卡的改版 BIOS。

---

## 二、数值精度：0.96 的 NLL 差还没解决，但嫌疑已大幅收窄

### 已证明「我们更准」

用独立写的 numpy 双精度 Q6_K 参考实现（直接读 GGUF 的 210 字节原始块）三方对比：

| matvec | 我们 vs 双精度 | llama.cpp vs 双精度 |
|---|---|---|
| `wq_a` (5120→1280) | **1.181e-07** | **4.358e-03** |
| `wkv` (5120→512) | **6.426e-08** | **2.686e-03** |

**我们的 GPU GEMV 准 4 个数量级。** llama.cpp 的噪声来自
`ggml-cpu.c:311` 里 K-quant 的 `vec_dot_type = GGML_TYPE_Q8_K` ——
**CPU 后端默认、无条件把激活量化成 int8 再点积**，误差 `1/127/√3 ≈ 4.5e-3`，实测 4.36e-3。

> **结论：llama.cpp 不能当数值参照。它有 4e-3 的激活量化噪声。**
> 但这**解释不了** 0.96 的差距 —— 噪声只会让 NLL 变差，而 llama.cpp 的 NLL 反而更低。

### 已划掉的嫌疑（全都是硬数据）

| 嫌疑 | 结论 |
|---|---|
| GPU Q6_K GEMV 精度 | 排除，1.18e-07 |
| **e4m3 KV 量化** | **排除**。真实数据 relL2 = **2.4948%**，正好符合 e4m3 的理论精度（3 位尾数、`\|x\|/scale≈90` → 半格 4.4%、均匀分布 RMS 2.5%）。压成 0 的元素 **0/512**。经 softmax 后 `dw/ds ≈ 0.15`（压缩不是放大），权重只动 0.3~0.6%；再经 `hc_post` 的 0.0754 注入系数，L1 残差只差 0.23% → 值 0.145 NLL。**量级完全自洽，不是 bug。** |
| `DSV41_NO_ACTQ` 是否真关掉 | 是真关的。`KvDtype dtype_ = F32`，`act_quant_dequant_inplace` 是模拟量化，`NO_ACTQ=1` 整步跳过 |
| 路由 matvec | 排除，8.1e-07 |
| mHC Sinkhorn | 结构/方向/eps 全对，`comb` 列和恰为 1.0000（无转置 bug） |
| swiglu / sqrtsoftplus / RMS eps | 逐字一致 / 差 1e-7 / eps 9.99e-21 读对了 |
| `wo_a` 8 组分组 | 逐步对照官方 `model.py`，**我们是对的** |
| `attn_sink` | 官方 `[64]` F32、-0.70~+0.52、per-head 进分母、不乘 `1/√512`，逐项一致 |
| engram 注入位置 | 正确（关掉反而更差） |

### 下一个嫌疑：压缩 KV / indexer（**完全没验过，覆盖面 38/40 层**）

```
compress_ratios：层 2-19 = 2，层 20-39 = 1  →  38 层都走压缩路径
pos < ratio 时没有行 → 第 0 层、甚至前几步结构上看不到它
```

涉及：compressor（`wkv`+`wgate`+softmax 加权+norm）、latent 的 RoPE、
`fp4_act_quant(latent, 16, e4m3)`、indexer 的 `top_k=512` /
`candidate_block_size=8` / `candidate_top_k_blocks=2048`、
跨层共享（`kv_source_layers=[2,8,14,20]`、`indexer.source_layers` 8 层）。

**正好符合「噪声解释不了符号、需要系统性偏差」这个判断。**

### 下一步：一条测量定方向

**逐 token NLL 差值序列**（子 Agent 已把两边 PPL 循环都加了 `[PT] <i> <nll>` 输出并重编好）：

| 差值形状 | 指向 |
|---|---|
| 恒定（每步都差 ~0.9） | 某个全局尺度/精度问题 |
| **随位置增长** | **压缩路径**（压缩行数 = `(pos+1)/ratio` 随位置线性增长） |
| 集中在少数几步 | 特定 pattern（如 indexer 选错 block） |

我们侧 63 token 约 2 分钟，llama.cpp 侧约 90 秒。

---

## 三、速度：已交付的与「白捡未做」的

### 已交付（全部逐位一致，token 序列不变）

| 改动 | 收益 | 提交 |
|---|---|---|
| 专家批量入队（960 → 40 次同步/token） | 2729 → 2064 ms | `042747e` |
| GEMV warp kernel 4 路累加（破依赖链） | → 1389 ms（累计 1.96×） | `bb5553b` |
| 常驻专家池（528 专家在空闲卡） | 2250 → 1300 ms（1.73×） | `94d40d5` / `bcb0c01` |
| **MoE 路由并行化（16 线程行分区）** | **34.1 → 12.0 ms（2.85×）** | `473a9db` / `157b138` |

### 白捡但**没做**（等数值基线干净后再动）

| 优化 | 收益 | 风险 | 前置条件 |
|---|---|---|---|
| **`gate_inp` 改 BF16 存储** | **2×（322→161 MB）** | **零** —— 196 万个数 **100.0000%** 都是 BF16 可精确表示的，路由 100% 不变，`mean\|Δs\|=0.0000` | 无 |
| **`gate_inp` 上 GPU + x/y 驻留显存** | 11.95 → **0.94 ms/token**（12~17×） | 需改 `gemv_f32.cu`，会碰数值链路 | NLL 修好 |
| 两者叠加 | **0.35~0.47 ms/token（25~34×）** | | |

**不能用 INT8**：L20 有 23.4% 的 query 会换掉第 6 个专家。

### CPU 侧已经到顶

```
gate_inp matvec 的算术强度 = 0.5 FLOP/byte，纯带宽受限
可达上限 6.7 GFLOP/s（不是 50 —— 我之前的「慢 20 倍」判断是错的）
CPU 硬下限 = 314 MB ÷ 45~51 GB/s = 6.2~7.0 ms/token
现在 8.24 ms（纯自旋）/ 11.5 ms（睡眠混合，默认）
```

自旋 vs 睡眠：纯自旋多花 **14 个核**只换 3.3 ms/token，端到端占比 0.33% →
**默认保持睡眠混合**，要最后 3 ms 用 `DSV41_ROUTE_SPIN=2000000000`。

---

## 四、必须记住的机器事实（会坑死人的那种）

1. **不同核组读带宽差 3 倍**：绑核 0..35 只有 18 GB/s，绑核 36..71 或不绑核 45 GB/s。
   **任何绑核「优化」都可能让路由慢 3 倍。** 代码里的线程池故意不绑核。
2. **页冷时 40 层扫略要 166 秒，页热只要 0.18 秒 —— 差 900 倍。**
   所以加了 `gate_inp` 常驻副本（`DSV41_ROUTE_PIN=0` 可关），价值不是提速而是消除尾延迟。
3. **`refgen` 的 `lazy_mode`**：`LAZY_MODE_ON` 一轮 **50 秒**（vs OFF 的 **10 分钟**），
   且 `TOP 0` 输出逐位不变。**所有 llama.cpp 对比都该用 ON。**
4. **llama.cpp 是 Unity 构建**：改 `src/models/*.cpp` 后 ninja 报 "no work to do"，
   改动静默不生效，必须 touch
   `E:\llamacpp-upstream-build\src\CMakeFiles\llama.dir\Unity\unity_1_cxx.cxx`。
5. **改任何头文件必须删 build 全量重建**，否则固定 `0xC0000005`（偏移 0x1ddcc）。
   今天踩了两次，第二次连 HEAD 版本都崩，靠「stash 回 HEAD 仍然崩」才确认不是代码问题。
6. **`extract_layer_inputs()` 断言每 token 恰好 `n_embd` 个 float** ——
   导中间张量必须 `ggml_pad` 补零到 5120。
7. **源文件是 CRLF**；Python 打补丁先 `.replace('\r\n','\n')` 再匹配。
8. **不要用 PowerShell 的 `(Get-Content -Raw)|Set-Content` 改 UTF-8 中文文件**。
9. **`matvec_quant` 曾在 GPU 失败时静默回退 CPU**，掩盖了 10~20 倍损失。
   现在会打 `[GEMV] GPU 路径失败` 告警（前 8 条）。**这类静默回退是隐蔽的性能杀手。**

---

## 五、重要模型事实

```
gate_inp 40 层全部是 [5120, 384] F32，共 322 MB
e_score_correction_bias 的 384 个值全在 9.59~9.88（std 0.036），不是 V3 那种小量级
sqrtsoftplus 后除第 1 名（2.33）外其余全挤在 0.42~0.45
  → 第 2~6 名基本由 bias 决定，第 6/7 名 margin 中位数约 1e-3
模型是高增益系统：残差 rms 0.156 → 13138（8 万倍）
  → 每层每个 matvec 的 4e-3 噪声够放大成 1 个 logit
  → 但反过来，我方任何系统性偏差同样被放大 8 万倍
```

---

## 六、工具与产物

| 路径 | 用途 |
|---|---|
| `docs/ALIGN-2026-11-15.md` | RT Core 两轮评估 + NLL 归因 + 环境陷阱（完整） |
| `docs/MOE-ROUTE-RTCORE-REPORT.md` | RT Core 路由评估的报告（33 行扫参表 + 真实权重验证） |
| `F:\DSH工作区\rtcore-moe\` | RT Core 基准源码 + 真实权重 `gate_inp_L0/L20.bin` |
| `%TEMP%\gguf_dump_tensor.py` | GGUF 裸张量导出（`ne0` 变化最快，二维要 `reshape(ne1,ne0).T`） |
| `%TEMP%\dsv41nll\REPORT.md` | 子 Agent 的数值定位报告（含 40 层路由表、四子块表） |
| `%TEMP%\cmp_topk.py` | 对比两边 `TOP` 行（Top-1/Top-5/logit 差） |
| `cpp/tools/diag_gemv_bench.cu` | Q6_K/Q5_K/Q8_0 GEMV 基准（target `diag_gemv_bench_cu`） |
| `cpp/tools/diag_route_bench.cpp` | 路由归因 + A/B 台架 |

### 自研引擎的调试开关

```
DSV41_STAGE_PROF=1        每 token 打全部 20 个分段耗时
DSV41_POS_TRACE=1         每步打 TOP-5 logits（与 refgen 格式一致，可直接 diff）
DSV41_FORCE_TOKENS=<file> 教师强制（把 KV 钉在参照轨迹上）
DSV41_PPL / DSV41_PPL_IDS NLL 模式（文本或 token id 序列）
DSV41_NO_ACTQ=1           关掉 act_quant 模拟量化
DSV41_NO_GPU_EXPERTS=1    专家强制走 CPU
DSV41_ROUTE_THREADS/SPIN/MT/PIN  路由并行化参数
DSV41_NO_RESIDENT_POOL=1  关常驻池（对比用）
DSV41_EXPERT_GPU / DSV41_RESIDENT_GPU  显式指定角色卡
```

---

## 七、下一步优先级

1. **恢复卡 1**（物理断电重插）—— 否则所有速度数字都要按单卡重新建立基线
2. **逐 token NLL 差值序列** —— 一条测量把 0.81 切成「系统性 / 位置相关 / 偶发」三类
3. 若指向压缩路径 → 查 `csa2.cpp` 的 compressor / indexer / fp4 latent 量化
4. 数值修好后 → 做 BF16（零风险 2×）+ gate_inp 上 GPU（12~17×）
