# DeepSeek-V4.1-Flash-1017 推理引擎 — 交接文档

> 初版 2026-10-24，2026-10-25 更新（GPU 路径接入完成）。所有数字均为实机核对结果。
> 凡标「未验证」的条目，接手前应自行复现；核对方式见 §13。

> **硬件前提（2026-10-25）**：当前只有 **1 张** CMP 40HX 可用（另一张已掉线，不影响开发）。
> 用户明确说明：GPU0 是 Gen2 x16，GPU1 是 Gen1 x8；若实测不符，是接触不良/信号串扰，不是配置错误。
> **除测试外不要再检查硬件。**

> **构建铁律**：改动 `include/*.hpp` 里的**任何结构体成员**之后，必须删掉整个 `build/` 目录重编。
> 本项目已因此踩坑两次：增量构建只重编直接依赖的 .cpp，其它 .obj 仍按旧布局访问字段，
> 表现为「加载成功但 valid() 为 false」「forward 报参数为空」这类无法从源码看出的错误。


## 1. 项目是什么

一个用 C++20 / CUDA 从零实现、专门服务 **DeepSeek-V4.1-Flash-1017**（UD-IQ1_S 5 分片量化）的推理引擎。
架构参照 **Strata**（分层存储 + 按需搬运 + 专家切片），目标不是做一个通用推理框架，而是把
「748B-A16B 的模型压进 2× 8 GiB 显存 + 大内存 + 慢链路的单机」这件事做通。

代码规模（实测）：

| 类别 | 行数 |
|---|---|
| 实现（`include` + `src`，含 CUDA） | **11,823** |
| 测试与诊断（`tools`） | ~7,300 |

CUDA 源文件：`expert_mover.cu`、`gemv_qk.cu`（Q6_K/Q5_K）、`gemv_f32.cu`（F32/BF16）、`iq1s.cu`。


## 2. 六层存储设计（原始需求）

这是本项目**必须守住的语义**，改动实现前先读这一节。

### 2.1 层级定义

| 层 | 语义 | 介质 | 可置 0 |
|---|---|---|---|
| L1 | 显存 + CPU 的 L1–L3 缓存 | VRAM / CPU cache | 否 |
| L2 | RAM | DIMM | 否 |
| L3 | 傲腾 | Optane | **是** |
| L4 | SSD 缓存 | NVMe / SATA SSD | **是** |
| L5 | GGUF 所在层 | 当前为 E: 盘 | 否 |
| L6 | 网络 range 拉取 | HTTP / FTP / WebDAV | 是 |

对应代码：`include/tier_model.hpp:32-39`（`enum class Tier`）。

### 2.2 关键约束（逐条，都是硬约束）

1. **拆专家到不同卡，不拆层。** 一个专家整体落在一个 L1 单元里，绝不把一个专家的张量劈到两处。
   允许多个专家分散到 GPU0 / GPU1 / NUMA0 / NUMA1，但不允许「某层的权重一半在这里一半在那里」。

2. **单个专家不跨 NUMA 节点。** 同理，专家内部不跨节点切分。

3. **L1 是四个整体**（`tier_model.hpp:57-70`）：`GPU0` / `GPU1`（显存）、`NUMA0` / `NUMA1`（CPU 及其
   L1~L3 缓存）。CPU 侧的**容量**按该 NUMA 节点可用内存计，但**价值**取决于该节点的 **L3 容量**而非内存带宽：
   DDR4 这类窄带内存（34~76 GB/s）跑专家流式会直接拖慢推理，真正能让 CPU 帮扶起来的是大三缓平台
   （Xeon Max 的 HBM+L3、EPYC 3D V-Cache 的 786 MB L3）——热专家命中 L3 时根本不走内存。

4. **每卡可设保留显存量**，默认 0：`GpuWeightStore::init(devices, reserved_per_gpu, error)`
   （`gpu_weights.hpp:75`）。实测 `gpu_store_test`：`卡 0: 总 7969 MiB, 保留 0 MiB`。

5. **KV cache 混合精度，K/V 可独立设精度**：`HybridKvPolicy` / `KvSegment{upper_ratio, k_bits, v_bits}`
   （`tier_model.hpp:174-190`），按上下文位置比例分段、每段给 k_bits / v_bits。
   空 segments 时返回 `{16,16}` 而非崩溃（`back()` 对空 vector 是 UB，这是必须守住的边界）。

6. **L6 是协议 range 拉取，不是 SMB 挂载。** 用户明确要求走 HTTP/FTP/WebDAV 的 HTTP **Range** 请求，
   **不是**把网络盘映射成盘符。代码见 `NetworkSpec`（`tier_model.hpp:159-172`）。
   **该结构体只是配置声明，拉取实现尚未写（见 §6.3 ③）。**


## 3. 模型架构事实（已实测确认）

以下不是从 model card 抄的，是从 GGUF 元数据 + 权重形状实际量出来的。

### 3.1 层结构

- **40 层扁平 Block**，**没有**官方 model card 声称的「20+20 CED 结构」——早期照 model card 写成 20+20
  全部对不上，实测就是 40 个同构 block 顺序排列。
- `compress_ratios` 共 **43 项**（`transformer.cpp:26` 的 `kRatios[43]`）：

  ```
  { 0,0, 2 x18 (层2-19), 1 x20 (层20-39), 0,0,0 }
  ```
  层 0-1 → ratio 0（不压缩，纯滑窗）；层 2-19 → ratio 2；层 20-39 → ratio 1；后 3 项（40-42）给 MTP / engram。
- 层角色由 `build_layer_roles(...)` 生成，KV 源 `kKvSrc[4]={2,8,14,20}`、
  indexer 源 `kIdxSrc[8]={2,8,14,20,24,28,32,36}`（`transformer.cpp`）。

### 3.2 mHC（multi-Head Hyper-Connections）

- **4 条残差副本**（`hc_mult = 4`），残差流宽度 `dim * 4 = 20480`。
- Sinkhorn **20 次迭代**（`mhc.hpp:44`）；实现里循环 `sinkhorn_iters - 1` 轮，因为循环前已归一一次（`mhc.cpp:130-133`）。
- `norm_eps = 1e-20`（`mhc.hpp:46`），用 mean 不是 sum。

### 3.3 CSA2（压缩稀疏注意力 v2）

- `attn_sink` 加在 **softmax 分母**上，不是加到分子或事后修正。
- score 下限用 **-1e30 而非 -inf**（`csa2.cpp:15-18` 的 `kNegHuge`）：全是 -1 的行否则会算出
  `exp(-inf - (-inf)) = NaN`。
- 压缩路径：`compressor_kv` 5120 → 512，`indexer_attn_q_b` 1280 → 4096。

### 3.4 MoE

- 打分 `sqrtsoftplus(logit / gate_temp)` = `sqrt(log1p(exp(x)))`；直接 `log(1+exp(x))` 在 x 大时溢出，故用 `log1p`。
- `noaux_tc` 偏置**只影响专家选择**，不影响最终加权和。每层 **384 个专家**（实测 `load_test`）。

### 3.5 Engram

- 走 **n-gram 哈希查表**（`engram_hash.cpp`），不是神经网络前向。
- 实测参数（`engram_test`，part1）：层数 2、ngram=4、heads=8、每位置 24 个行号；token_map 129280 项、
  压缩词表 99092。权重张量 `per_layer_token_embd.weight` **位于 part5**，当前未下载。

### 3.6 专家张量布局（很重要）

专家张量形状 `(5120, 2304, 384)`：前两维是专家内部矩阵 `(in, out)`，**最后一维是专家号**。
**块对齐**——按 expert 切片后每块起始地址对齐，因此可 `pread` 单专家而无需线性扫描。
`expert_slice.cpp` 实测：一个专家 = gate 2.304 + up 2.304 + down 2.304 = **6.912 MB**。


## 4. 已实现的模块（逐文件 + 测试数）

测试全部实跑，命令与环境见 §9。**24 个测试程序，1,102 项通过，1 项失败。**

### 4.1 测试矩阵（实跑结果）

**24 个测试程序，1,102 项通过，1 项失败，1 个崩溃。**

| 测试程序 | 覆盖模块（文件，行数） | 通过/失败 |
|---|---|---|
| `dsv41_test` | 配置 / 放置 / KV 策略 / 布局：`dsv41_config.hpp`, `placement.cpp`(338), `expert_layout.cpp`(151) | **148 / 0** |
| `dsv41_ops_test` | 算子 / 路由 / 采样 / engram 哈希 / tokenizer：`ops.cpp`(224), `moe.cpp`(77), `sampling.cpp`(120), `engram.cpp`(197), `tokenizer.cpp`(260) | **70 / 0** |
| `dsv41_mhc_test` | mHC：`mhc.cpp`(171) | **91 / 0** |
| `dsv41_csa_test` | CSA2 稀疏注意力：`csa2.cpp`(220) | **136 / 0** |
| `dsv41_pipeline_test` | 层角色 / 流水线：`layer_pipeline.cpp`(49), `prefill.cpp`(49) | **84 / 0** |
| `dsv41_sched_test` | 分层搬运调度：`tier_scheduler.cpp`(193) | **23 / 0** |
| `dsv41_dequant_test` | 量化解码器：`dequant.cpp`(299) | **125 / 0** |
| `dsv41_kvc_test` | KV 缓存：`kv_cache.cpp`(217) | **122 / 0** |
| `dsv41_fp8_test` | FP8 E4M3/E5M2：`fp8.cpp`(149) | **32 / 0** |
| `dsv41_spec_test` | 投机解码：`spec_decode.cpp`(91) | **30 / 0** |
| `dsv41_engram_fwd_test` | Engram 前向：`engram_forward.cpp`(124) | **68 / 0** |
| `dsv41_gpu_store_test` | GPU 权重常驻：`gpu_weights.cpp`(284) | **20 / 0** |
| `dsv41_mover_test` | 双缓冲搬运器：`src/cuda/expert_mover.cu` | **37 / 0** |
| `dsv41_cuda_test` | IQ1_S GEMV + 反量化：`src/cuda/iq1s.cu` | **8 / 0** |
| `dsv41_qk_test` | Q6_K/Q5_K GPU GEMV：`src/cuda/gemv_qk.cu` | **4 / 0**（未给路径，跳过真实权重） |
| `dsv41_load_test` ✅需参数 | GGUF 载入 / 专家切片：`gguf_loader.cpp`(438), `expert_slice.cpp`(126) | **30 / 0** |
| `dsv41_compress_test` ✅需参数 | CSA2 压缩路径：`csa2_compress.cpp`(246) | **27 / 0** |
| `dsv41_prefill_test` ✅需参数 | 批量 prefill 原语：`prefill.cpp` | **20 / 0** |
| `dsv41_linear_test` ✅需参数 | Linear / Embedding / Head：`linear.cpp`(149) | **50 / 0** |
| `dsv41_attn_test` ✅需参数 | 注意力前向：`attention_forward.cpp`(338) | **19 / 0** |
| `dsv41_moe_test` ✅需参数 | MoE 前向：`moe_forward.cpp`(196) | **34 / 0** |
| `dsv41_engram_test` ✅part1 | Engram 哈希（真实权重）：`engram_hash.cpp`(169) | **121 / 0** |
| `dsv41_meta_test` ✅需参数 | 真实元数据 / tokenizer | **14 / 1** ⚠ |
| `dsv41_e2e_test` ✅需参数 | 端到端：`transformer.cpp`(300), `block_forward.cpp`(205) | **崩溃** ⚠ |

⚠ `dsv41_meta_test` 唯一失败项：`找不到 per_layer_token_embd.weight` → engram 表构建失败。
根因是 part5 未下载，**不是代码 bug**。

⚠ `dsv41_e2e_test` 在载入阶段崩溃（`0xC0000005` 访问违例），stdout 缓冲导致无输出。
但 `diag_layers`（同样 4 分片、同样 40 层）能跑完并给出 `最大 logit = 13.3371`，
`diag_gen` 能完成 prefill + 2 步生成。**崩溃点尚未定位，未验证**，详见 §6.3 ⑥。

### 4.2 未被 CMake 收录的源码

`tools/` 下有 6 个诊断源码**只存在于构建副本**、NAS 上没有：
`diag_40.cpp`、`diag_crash.cpp`、`diag_engram_state.cpp`、`diag_gen.cpp`、`diag_layers.cpp`、`diag_load.cpp`。
`diag_gpu_compare.cpp` 在 NAS 上存在但**未列入 CMakeLists**（构建副本的 CMakeLists 有，NAS 的没有）。


## 5. 关键 bug 修复记录（价值最高的一节）

这些是踩过的坑，重写时极易复现。每条给出「现象 / 根因 / 修法」。

### 5.1 mHC 的 `hc_fn` 布局搞反 → 全盘皆错

- **现象**：所有层残差混合都得到看似合理但完全错误的结果，输出乱码；单看 mHC 单测（数值范围合理）发现不了。
- **根因**：`hc_attn_fn` 在 GGUF 里形状是 **(20480, 24)** = `(hc*dim, mix_size)` = **(in, out)**。
  torch 侧是 `[out, in] = [24, 20480]`，GGUF 存其转置（与「dims[0] 变化最快」的行主序一致）。
  早期按 `[mix_size, stream]` 索引（`row = hc_fn + r * stream`），把 in/out 搞反了。
- **修法**：改按 `col = hc_fn + o * stream` 取第 `o` 个输出的列，内层遍历 `i`（`mhc.cpp:47-64`）；
  元素 `(in=i, out=o)` 位于 `hc_fn[i + o*stream]`。定位说明保留在 `mhc.cpp:49-56`。

### 5.2 注意力 KV 表必须按「环形槽号」索引

- **现象**：pos=0 时正常，**pos>0 时取到空行**，输出开始发散。
- **根因**：KV 是环形缓冲，位置 `p` 写入槽 `p % window_size`（`kv_cache.hpp:8`）。索引列表 `widx` 存的是
  **环形槽号**（0..window_size-1），但早期把 KV 按 `s = 0..n_kv-1` 顺序读进 `kv_table` 连续行再用槽号去查。
- **修法**：`kv_table` 长度 = `window_size`，按槽号逐槽 `read_window(slot, ...)` 装载（`attention_forward.cpp:251-261`）。
- **教训**：任何「索引 → 行号」映射，先确认索引空间语义是逻辑位置还是物理槽号。

### 5.3 `ggml_block_info` 缺 Q5_K 分支 → 层 27+ 加载失败

- **现象**：前 27 层正常，从某层起报类型不支持 / 尺寸算错。
- **根因**：模型前段用 **Q6_K**、后段切到 **Q5_K**（实测 Q6_K 220 个、Q5_K 65 个）；`ggml_block_info`
  类型表漏了 Q5_K 返回 false，该层权重被视为无效。
- **修法**：补齐 Q5_K = {256 elems, 176 bytes}（`gguf_loader.cpp:227`）。
  **教训**：不能假设「一个模型只用一种量化类型」，必须逐张量读类型。

### 5.4 CUDA 源文件带 UTF-8 BOM → nvcc 报 "missing closing quote"

- **现象**：`nvcc fatal : missing closing quote` 之类，报在一行看起来完全正常的代码上。
- **根因**：`.cu` 开头有 UTF-8 BOM（U+FEFF），nvcc 把它当普通字节塞进预处理行；**源文件里的中文字符**
  在 `chcp 936` 环境下也会触发同类问题。
- **修法**：① 保存 `.cu` 为**无 BOM** UTF-8（当前 3 个 .cu 均已确认无 BOM，首字节 `47,47,32` = `// `）；
  ② 给 CUDA 传 `/utf-8` **必须写成 `-Xcompiler=/utf-8`**，裸 `/utf-8` 会被当成绝对路径输入文件；
  ③ 只给 CXX 加而漏掉 CUDA 也不行（中文注释会出问题）。
- **相关坑**：`add_compile_options` 会把参数塞给所有语言含 CUDA，`/W4 /utf-8` 直传会让 nvcc 报
  `A single input file is required for a non-link phase`；须用生成器表达式按语言分流（`CMakeLists.txt:7-26`）。

### 5.5 `BlockWorkspace` 不能跨层共用

- **现象**：单层跑没问题，接成 40 层后偶发数值异常 / 越界。
- **根因**：各层 `compress_ratio` 不同（0 / 1 / 2），压缩 KV 长度不同；共用一块 workspace 会让上层按
  ratio=2 写的缓冲区被下层按 ratio=1 读，长度与语义都不对。
- **修法**：workspace 按层分配（或按 ratio 分组），不得跨层复用。


## 6. 当前状态与已知限制

### 6.1 已跑通的部分

- 单步前向：40 层全链路可算完，`diag_layers` 输出 `最大 logit = 13.3371`；`diag_gen` 能完成 prefill + 多步生成
  （实测 token 24043 → 92773）。
- 历史记录的端到端输出为 `<beginofsentence>她在盛世`、**0.015 tok/s（纯 CPU）**。
  该文本本轮未复现（e2e 崩溃），标注 **未验证**。

### 6.2 单 token 的权重读取量（实测口径）

| 部分 | 大小 |
|---|---|
| 专家 | 1.94 GB |
| 注意力 | 4.15 GB |
| LM head | 0.54 GB |
| **合计** | **6.63 GB** |

- IO 下界 6.63 GB ÷ 2.0 GiB/s ≈ **19.5 秒**；实测单 token 65.5 秒 → **CPU 反量化占约 70%**。
- `verify` 规划口径：每 token 必需 54.19 MB、链路 2.0 GiB/s、50 ms 内可搬 100.0 MB。

### 6.3 必须诚实写出的缺口

**① CUDA 已接入，但推理时默认不启用 —— 措辞需要修正**

早期文档说「`dsv41_core` 不链接 `dsv41_cuda`，推理全程走 CPU」。**这句现在不成立**：
`CMakeLists.txt:157-160` 让 `dsv41_core` PUBLIC 链接 `dsv41_cuda` 并定义 `DSV41_WITH_CUDA=1`；
`dsv41_core.lib` 里 `gpu_matvec` 是**已定义**符号（`SECT18E`）而非 UNDEF；
`linear.cpp:111` 有真实分派；`transformer.cpp:69-82` 在 `p.gpu_devices` 非空时初始化 `gpu_store_` 并传给 `load_block_weights`。

**但** `tools/test_e2e.cpp` 从未设置 `p.gpu_devices`，故 `gpu_store_` 是空壳、`w.gpu` 恒为 `nullptr`，
40 层推理**实际仍全程 CPU 逐行反量化**。

→ 正确表述：**CUDA 通路已打通并默认编译进来，但 e2e 驱动没开启它；当前唯一的端到端结果是 CPU 跑出来的。**

**② 六层调度器有实现和测试，但未驱动真实推理**

`tier_scheduler.cpp` / `placement.cpp` 有 23 + 148 项测试通过，但 `transformer.cpp` 里**搜不到任何
`sched` / `tier` / `placement` 引用**——Transformer 直接读 mmap，绕过了调度层。

**③ L6 网络 range-fetch 后端未实现**

`NetworkSpec` 只有结构体声明（`tier_model.hpp:159-172`）和配置校验（`tier_model.cpp:52` 只检查
「启用时是否给了 base_url」），**没有任何 HTTP 客户端代码**。

**④ engram 前向未用真实权重验证**

`engram_forward.cpp` 写完且自测 68 项通过，但用的是合成数据。真实 `per_layer_token_embd.weight` 在
part5，**part5 未下载**，故 `dsv41_meta_test` 的 engram 部分失败。**整条 engram 链路尚未做过真实权重验证。**

**⑤ CSA2 compressor 用「kv 范数」替代官方 wgate 门控**

官方实现里 compressor 有 `wgate` 门控张量，但 **UD-IQ1_S 的 GGUF 里没有**（实测 part3 只有
`attn_compressor_kv` / `attn_compressor_gate`）。当前用 kv 范数做替代门控，是**简化**而非等价实现；
compress 测试 27 项通过只证明代码自洽。

**⑥ e2e 崩溃未定位（未验证）**

`dsv41_e2e_test` 在 4 分片载入阶段 `0xC0000005` 崩溃，stdout 无输出（缓冲未刷）。同机 `diag_layers`
（40 层前向成功）与 `diag_gen`（生成成功）都正常，崩溃很可能在 e2e 专有路径上（tokenizer 构建 /
`generate` / `--gen` 解析），**但未验证**；接手者应用 `setvbuf(stdout, nullptr, _IONBF, 0)` 重跑定位。

**⑦ 构建副本与 NAS 存在源码漂移**

| 项 | NAS (`F:`) | 构建副本 (`Temp`) |
|---|---|---|
| `tools/*.cpp` | 30 | 36（多 6 个 diag） |
| `CMakeLists.txt` | 8,386 B / 203 行 | 8,611 B / 208 行（多 `diag_gpu_compare`、`diag_load` 两目标） |

**方向是构建副本更新**。接手第一件事应是把构建副本的 diag 源码与 CMakeLists 反向同步回 NAS，
否则从 NAS 重新拷贝会丢掉这批诊断工具。


## 7. 待办（按优先级）

### P1. CUDA 真正接进推理路径（把零件变引擎）

零件已全部就绪且测试通过，缺的是「在 e2e 里开启」：① 在 `test_e2e.cpp` 的 `ModelParams` 设
`p.gpu_devices = {0, 1}`；② 处理显存容量——单专家 6.912 MB × 384 专家 = 2.65 GB/层，两张卡各 7.8 GiB
装不下整层，必须靠 `ExpertMover` 按需轮换（37 项测试已过，但**从未在真实推理中调用过**）；
③ 补 `GpuWeightStore` 淘汰策略——目前 `ensure()` 是「装了就不动」，没有 LRU。

### P2. 六层调度驱动真实推理

让 `Transformer::forward_token` 通过 `tier_scheduler` 取权重而非直读 mmap。做完这步，「六层设计」才从文档
变成运行时行为。

### P3. GSQ RCO 适配（见 §8，新需求）

### P4. DSpark 接入（**未验证**：本项目内尚无任何 DSpark 代码或文档，需求细节需与用户确认）

### P5. L6 网络后端

实现 HTTP Range 拉取。`NetworkSpec` 已有完整字段（protocol / base_url / 认证 / cache_dir /
max_connections / min_range_bytes / tls_verify），照着填即可。


## 8. GSQ RCO 是什么（重要，新需求）

### 8.1 结论

**GSQ-RCO 不是新张量类型，是 ISTA DASLab 的非均匀混合精度 GGUF 量化方案。**

文件自述（`general.description`，实测读出）：

> `GSQ-RCO non-uniform mixed-precision GGUF (Deep Algorithms and Systems Lab, ISTA)`

元数据证据（`E:\Strata-data\models\IQ2_XS\Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf`，GGUF v3，1223 张量，73 kv）：

```
general.name           = Qwen3.8-Flash-Next GSQ-RCO
general.quantized_by   = ISTA DASLab
general.tags           = ARRAY[2] { gsq-rco, ista-daslab }
general.size_label     = 512x56B
general.architecture   = qwen4exp
general.file_type      = 20
general.quantization_version = 2
quantize.imatrix.file  = imatrix-qwen3.8-flash-next.gguf
quantize.imatrix.entries_count = 926
```

「非均匀」的含义：**同一个张量名在不同层用不同量化类型**。实测（48 层模型，逐层统计）：

| 张量名 | 用了几个类型 | 分布 |
|---|---|---|
| `ffn_down_exps.weight` | **1** | type 42 × 48（全部层） |
| `ffn_gate_exps.weight` | 3 | type 22 × 34 层；type 16 × 11 层；type 29 × 3 层 |
| `ffn_up_exps.weight` | 3 | 同 gate（22/16/29，层号一致） |
| `ffn_down_shexp.weight` | 3 | type 20 × 36；type 8 × 7；**type 42 × 5** |
| `attn_gate.weight` | 3 | type 21 × 11；type 23 × 22；type 14 × 3 |
| `ffn_gate_shexp.weight` | 3 | type 21 × 9；type 14 × 8；type 23 × 31 |
| `ffn_up_shexp.weight` | 3 | type 23 × 26；type 21 × 14；type 14 × 8 |
| `ssm_out.weight` | 3 | type 23 × 29；type 21 × 6；type 14 × 1 |
| `attn_k.weight` | 3 | type 14 × 3；type 23 × 8；type 21 × 1 |
| `attn_output.weight` | 3 | type 21 × 1；type 23 × 10；type 14 × 1 |
| `attn_qkv.weight` | 2 | type 23 × 35；type 21 × 1（层 40） |
| `attn_q.weight` | 2 | type 23 × 11；type 21 × 1（层 35） |
| `attn_v.weight` | 2 | type 23 × 7；type 14 × 5 |

注意 `attn_gate.weight` 的 type 21/23/14 与文档预期的「IQ3_S/IQ4_XS/Q6_K」**一一对应**（见 8.2 的编号映射）。

### 8.2 类型编号与块大小（实测反推）

本文件里 ggml 编号与块长的对应（用相邻张量偏移差 ÷ 元素数精确反推，每个类型的所有样本完全一致）：

| 类型号 | 名称 | 每元素字节 | 块长 | 本文件中张量数 |
|---|---|---|---|---|
| 0 | F32 | 4.000000 | 1/4 | 292 段 |
| 1 | F16 | 2.000000 | 1/2 | 1 |
| 8 | Q8_0 | 1.062500 | 32/34 | 7 |
| 14 | Q6_K | 0.820313 | 256/210 | 29 |
| 16 | IQ2_XXS | 0.257813 | 256/66 | 22 |
| 20 | IQ4_NL | 0.562500 | 32/18 | 36 |
| 21 | **IQ3_S** | 0.429688 | 256/110 | 44 |
| 22 | IQ2_S | 0.320313 | 256/82 | 68 |
| 23 | IQ4_XS | 0.531250 | 256/136 | 181 |
| 29 | **IQ1_M** | 0.218750 | 256/56 | 6 |
| 30 | BF16 | 2.000000 | 1/2 | 483 |
| 42 | **未知** | **0.281250** | **256/72** | **53** |

（`size_label = 512x56B` 与 type 29 的 56 字节/块吻合，可交叉印证。）

### 8.3 补解码器前必须先搞清的一件事：网格表规格

这是最容易踩空的地方，**在动 IQ3_S / IQ2_S / IQ1_M 之前务必先读这一条**。

本项目的 IQ 系列解码器**用的不是 ggml 标准网格表**，而是小尺寸自定义表（`dequant.cpp:13-35`）：

| 表 | 条目数 | 用途 | 代码注释明确说明 |
|---|---|---|---|
| `kIQ4NLValues[16]` | 16 | IQ4_NL 固定取值 | 「GGML 定义，属于格式的一部分」——与 ggml 一致 |
| `kTernaryGrid[16][8]` | 16 | IQ1_S | 「**非 ggml 的 1024 项**」 |
| `kQuadGrid[16][8]` | 16 | IQ2_XXS | 「**非 ggml 的 256 项**」 |

`dequant.hpp` 的头部注释写得很明确：

> Q6_K / Q5_K / Q8_0 / F32 / BF16 是精确实现，与 ggml 一致。
> IQ1_S / IQ2_XXS 用的是小型网格表（16 / 16 项），**不是 ggml 的 1024 / 256 项拟合表。**
> **结构正确，数值不等价。**

这意味着两件事：① 现有 IQ1_S / IQ2_XXS 解码器**能在本模型上跑出结构正确、量级相近的结果，但数值与
ggml 不等价**——这正是「端到端能吐出像话的 token、但没人能保证逐位正确」的根源，若要和 llama.cpp 对拍
这是第一个嫌疑点；② 新补的 IQ3_S(21) / IQ2_S(22) / IQ1_M(29) **必须先确定用哪套网格表**，直接照 ggml 的
512 / 256 / 1024 项表实现会与现有约定不一致，同一模型里不同张量走两套规格，数值上没法解释。

**建议顺序**：先拿一个已知答案的小张量（例如 8×256 的随机权重）用 llama.cpp 的解码结果做基准，
确认现有 IQ1_S 到底差多少，再决定「对齐 ggml」还是「延续小表约定」。**此对比本轮未做，未验证。**

### 8.4 适配要求

1. **逐张量读类型** —— 现有 `make_weight` 已符合，无需改动。
2. **补 4 个解码器**。当前 `gguf_loader.hpp:31-49` 的 `GgmlType` 枚举**缺少 IQ3_S(21)、IQ1_M(29)**
   （枚举只到 `IQ2_S = 22` / `IQ4_XS = 23`，中间没有 21，也没有 29），
   且 `ggml_block_info`（`gguf_loader.cpp:218-239`）缺 21 / 29 / 42 的块尺寸。

   现状盘点（实测）：

   | 类型 | 块尺寸在类型表里 | 有解码器 | 结论 |
   |---|---|---|---|
   | IQ2_S (22) | ✅ 已有 `{256, 82}` | ❌ | 补解码器即可 |
   | IQ4_XS (23) | ✅ 已有 `{256, 136}` | ❌ | 补解码器即可 |
   | IQ3_S (21) | ❌ | ❌ | 块尺寸 + 解码器都要补 |
   | IQ1_M (29) | ❌ | ❌ | 块尺寸 + 解码器都要补 |

   `test_gpu_store.cpp:79` 里有一句 `check(!gpu_gemv_supported(21), "IQ3_S 尚未实现")`，
   说明作者已知 21 号未实现——**补完解码器后这句断言要一并改掉**。

3. **类型 42 必须查清。** 实测分布：

   **53 个张量 = 48 个 `ffn_down_exps.weight`（覆盖全部 48 层，一层一个）+ 5 个 `ffn_down_shexp.weight`（层 6,7,11,22,30）**

   块大小已反推为 **256 权重 / 72 字节**（0.28125 B/元素，53 个样本完全一致），数据量 **10,802.2 MiB**
   （约占该文件 36.5 GiB 的 30%，第二大类型）。**72 字节/256 权重在已知 ggml 类型里没有对应项**，且与
   type 29（IQ1_M, 56B）、type 16（IQ2_XXS, 66B）都不同。推测是 GSQ-RCO 私有的「2-bit 级非均匀」块格式，
   但**具体位布局未验证**，需拿到 ISTA DASLab 的格式说明或参考实现才能解码——**这是适配的关键阻塞项**。
   `ffn_down_exps` 是该模型最大的专家权重之一，53 个张量 10.8 GiB 全依赖它，查清前**无法跑通任何前向**。

### 8.5 对新模型还有哪些前置条件

GSQ-RCO 文件是 **Qwen3.8-Flash-Next**（`general.architecture = qwen4exp`），不是 DeepSeek-V4.1。
这意味着即便把 4 个解码器补齐，本引擎**仍不能直接跑它**——至少还差：

- 新架构支持：该文件有 `ssm_out.weight`（Mamba 式状态空间输出）、`ple_conv1d.weight`、
  `output_hc_down/up.weight`、`attn_qkv.weight`（合并 QKV，而 V4.1 是分离的 `attn_k`/`attn_v`）。
  V4.1 的 `transformer.cpp` 不支持这些名字。
- 专家形状不同：该文件专家是 `(2560, 640, 512)`（512 专家、hidden 2560），
  而 V4.1 是 `(5120, 2304, 384)`（384 专家、hidden 5120）。`expert_layout.cpp` 的常量写死 V4.1。
- 层数不同：48 层 vs 40 层；`kRatios[43]` 与 `kKvSrc` / `kIdxSrc` 全部是 V4.1 专用。

→ **建议把 GSQ-RCO 工作定性为「量化解码器扩展 + 新模型适配」两件事**：先只做前者（补解码器 + 查清
类型 42），把新模型适配单独立项。


## 9. 调试工具箱

`build\` 下有 6 个诊断程序，**源码只存在于构建副本**（见 §6 缺口 ⑦），但它们是目前定位问题最快的工具。

| 程序 | 用法 | 作用 | 本轮实测 |
|---|---|---|---|
| `diag_layers` | `<4 分片>` | 载入 40 层 + 单步前向，打印最大 logit | ✅ `最大 logit = 13.3371` |
| `diag_gen` | `<4 分片>` | prefill + 2 步采样 | ✅ 24043 → 92773 |
| `diag_partial` | `<part1> <part2>` | 只载入可用层（0..16） | ❌ 崩在「载入 17 层」 |
| `diag_40` / `diag_crash` / `diag_engram_state` / `diag_load` | 见源码 | 各专项诊断 | 未运行 |
| `diag_gpu_compare` | — | CPU vs GPU 数值对比（**NAS 有源码但未进 CMake**） | 未构建 |

**排障建议**：`diag_partial` 与 `dsv41_e2e_test` 都崩溃而 `diag_layers` / `diag_gen` 正常，优先怀疑
`GgufLoader` 在分片不足时对张量表越界，或某只在 e2e 路径上被调用的 `std::vector` 尺寸为 0 却按下标访问。
另：`linear.cpp:106` 声称 GPU/CPU「逐位一致」，依据 `test_gpu_store` / `test_gemv_qk`，但后者本轮跳过真实
权重对拍，**该结论在真实权重上未验证**。


## 10. 环境与构建

### 10.1 实测环境

| 项 | 实际值 |
|---|---|
| MSVC | `D:\VS\BuildTools`（**不是** `C:\Program Files` 那个，那个已损坏） |
| MSVC 版本 | 14.44.35229.0 |
| CMake | 4.4.0 |
| CUDA | 13.3，`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` |
| 构建类型 | Release |
| `CMAKE_CUDA_ARCHITECTURES` | 75 |
| GPU | 2 × NVIDIA CMP 40HX，各 8192 MiB，SM 7.5，34 SM |
| RAM | **255.9 GiB**（实测 `TotalPhysicalMemory`） |
| CPU | 2 × Intel Xeon E5-2696 v3 @ 2.30 GHz，各 18 核 36 线程（共 36C/72T）→ 双 NUMA 节点 |

> ⚠ **与任务描述不符，已实测更正**：任务描述写「RAM 48 GiB」，实测 **255.9 GiB**。任务描述写「PCIe 只有
> 2.0 GiB/s」——`nvidia-smi` 显示 GPU0 `gen 1 x16`、GPU1 `gen 1 x8`（省电态读数，非负载态）；
> **2.0 GiB/s 是实际带宽测量结论，本轮未复测，沿用原值。**

### 10.2 路径

- 源码（NAS 映射，读写慢）：`F:\DSH工作区\推理引擎\`（实际 UNC：`\\192.168.1.249\nas\DSH工作区\推理引擎`）
- 编译副本（本地）：`C:\Users\Bge\AppData\Local\Temp\dsv41build\`
- 构建产物：`...\dsv41build\build\` —— 实测 **31 个 exe**（任务描述写 29，已过期）

### 10.3 构建命令（PowerShell）

```powershell
$tmp="$env:LOCALAPPDATA\Temp\dsv41build"
Copy-Item "F:\DSH工作区\推理引擎\cpp\include\*" "$tmp\include" -Recurse -Force
Copy-Item "F:\DSH工作区\推理引擎\cpp\src\*" "$tmp\src" -Recurse -Force
$env:PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64;$env:PATH"
cmd /c "cd /d `"$tmp`" && call `"D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && cmake --build build"
```

**注意**：上面只拷 `include` 和 `src`。要保留诊断工具还需拷 `tools\*`，且拷之前先把构建副本的 6 个 diag
源码同步回 NAS（见 §6.3 ⑦）。

运行任何 exe 前必须设 PATH 到 CUDA 的两个目录（`bin` 与 `bin\x64` 都要）。

### 10.4 测试命令

```powershell
$env:PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64;$env:PATH"
$b="C:\Users\Bge\AppData\Local\Temp\dsv41build\build"
$p="E:\dsv41\ud-iq1s\DeepSeek-V4.1-Flash-1017-UD-IQ1_S-0000"
$p12="$p`1-of-00005.gguf","$p`2-of-00005.gguf"
$p13=$p12 + "$p`3-of-00005.gguf"
$p14=$p13 + "$p`4-of-00005.gguf"

# 无参数（16 个）
& "$b\dsv41_test.exe"; & "$b\dsv41_ops_test.exe"; & "$b\dsv41_mhc_test.exe"
& "$b\dsv41_csa_test.exe"; & "$b\dsv41_pipeline_test.exe"; & "$b\dsv41_sched_test.exe"
& "$b\dsv41_dequant_test.exe"; & "$b\dsv41_kvc_test.exe"; & "$b\dsv41_fp8_test.exe"
& "$b\dsv41_spec_test.exe"; & "$b\dsv41_cuda_test.exe"; & "$b\dsv41_mover_test.exe"
& "$b\dsv41_qk_test.exe"; & "$b\dsv41_gpu_store_test.exe"; & "$b\dsv41_engram_fwd_test.exe"
& "$b\dsv41_verify.exe"

# 单分片
& "$b\dsv41_compress_test.exe" "$p`3-of-00005.gguf"
& "$b\dsv41_prefill_test.exe"  "$p`2-of-00005.gguf"
& "$b\dsv41_engram_test.exe"   "$p`1-of-00005.gguf"
# part1-3 / part1-4 / 端到端
& "$b\dsv41_linear_test.exe" @p13; & "$b\dsv41_attn_test.exe" @p13; & "$b\dsv41_moe_test.exe" @p13
& "$b\dsv41_load_test.exe" @p14; & "$b\dsv41_meta_test.exe" @p14
& "$b\dsv41_e2e_test.exe" @p14 --gen 8
```


## 11. 模型分片

### 11.1 现状（实测 `Get-ChildItem E:\dsv41\ud-iq1s`）

| 文件 | 字节数 | 内容 |
|---|---|---|
| `...-00001-of-00005.gguf` | 5,780,923 | 元数据（96 个 kv，0 张量） |
| `...-00002-of-00005.gguf` | 49,120,285,248 | 层 0-17（464 张量） |
| `...-00003-of-00005.gguf` | 48,899,707,008 | 层 17-32（391 张量） |
| `...-00004-of-00005.gguf` | 24,358,544,704 | 层 32-39（187 张量） |
| `...-00005-of-00005.gguf` | 110,595,290,592 | **engram —— 未下载** |

已下载合计约 **122 GiB / 233 GiB**（约 52%）。

### 11.2 SHA256（HF 的 `lfs.oid`）

```
part1  b843148a82de2b24df0c5a656669edbb9212eb69a41953249fe6c50d04186177
part2  4cb1b13e50db73650d6d9fcaf22cd938b4b2e993740c2abe6815f82107048461
part3  def479df0dca997b9cad4716f6375296c1f805887b5cde669105db99f0d9dd75
part4  863e1ba47e2479aedc9ce2cc3fe2f57e091548c943bd56d7dd149a771637a17d
part5  771805301e695d72d268151dfc43043581ba904298574aa879d4349cbe67b020
```

### 11.3 校验注意（踩过坑）

HF API 对同一个文件返回**三个**哈希：
- `lfs.oid` —— **这才是文件的 SHA256**，用它校验。
- `xetHash` —— 块（chunk）级哈希，**不能用来校验整个文件**。
- `sha256`（`siblings` 数组里偶尔也有）—— 与 `lfs.oid` 同值时才可用。

**曾因误用 `xetHash` 判为「文件损坏」，实际文件是好的。** 校验时认准 `lfs.oid`。


## 12. 设计哲学备忘

- **正确性优先于速度**：GPU 失败时静默回退 CPU（`linear.cpp:109-114`），显存不足不应让整个推理失败。
- **不臆测布局**：所有张量朝向（如 `hc_fn` 的 (in,out)）都是从实际 GGUF 读出再写进注释的，不是从 torch
  源码推的。新接张量时先打印 `shape` 再写索引。
- **测试跑真实权重**：凡带 `✅需参数` 的测试都是拿真 GGUF 跑的，合成数据的单测证明不了布局。


## 13. 核对记录

本轮（2026-10-24）实际执行过的核对：

- ✅ 列 `cpp\include\*.hpp`（30）与 `cpp\src\*.cpp`（29），逐文件统计：hpp 2,773 / cpp 5,553
- ✅ 读 `cpp\CMakeLists.txt` 全文（203 行），确认 `dsv41_core` 源文件 29 项、`dsv41_cuda` 3 个 .cu、
  `dsv41_core → dsv41_cuda` 单向依赖 + `DSV41_WITH_CUDA=1`
- ✅ 实跑 24 个测试程序，逐项记录 passed/failed（合计 1102 通过 / 1 失败 / 1 崩溃）
- ✅ `nvidia-smi` 查 GPU 型号、显存、PCIe 链路
- ✅ `Win32_Processor` / `Win32_ComputerSystem` 查 CPU 与内存
- ✅ GGUF 分片头解析（magic/version/n_tensors/n_kv）四个分片
- ✅ 解析 GSQ-RCO 文件 73 个 kv + 1223 张量，逐层统计类型分布
- ✅ 用相邻张量偏移差反推 12 种类型的精确块长
- ✅ `dumpbin /dependents` / `/symbols` 确认 CUDA 链接状态
- ✅ BOM 首字节检查 3 个 .cu
- ✅ 构建副本与 NAS 的 `tools` 目录、`CMakeLists.txt` 差异比对

**未做 / 未验证**：

- ❌ `dsv41_e2e_test` 崩溃根因（仅确认同机 diag_layers / diag_gen 正常）
- ❌ model card 声称的「20+20 CED 结构」与实测 40 层扁平的差异，未回溯官方文档确认哪个是最终事实
- ❌ PCIe 2.0 GiB/s 未复测
- ❌ 类型 42 的位布局（只确认了块长 72B/256）
- ❌ 输出文本「她在盛世」本轮未复现（e2e 崩溃，改用 diag_layers/diag_gen 验证前向与生成）

---

## 14. 【2026-10-25 更新】GPU 路径已接入推理

这是自上版以来最大的变化。上一版「CUDA 零件完整但缺驱动开关」的判断是对的，现在开关已接上。

### 14.1 新增文件

| 文件 | 作用 |
|---|---|
| `include/gpu_weights.hpp` / `src/gpu_weights.cpp` | `GpuWeightStore`：显存常驻管理 + `hold_slice_views` 子视图 |
| `include/cuda/gemv_qk.cuh` / `src/cuda/gemv_qk.cu` | Q6_K / Q5_K 的 GPU GEMV |
| `include/cuda/gemv_f32.cuh` / `src/cuda/gemv_f32.cu` | F32 / BF16 的 GPU GEMV |
| `include/cuda/gemv_iq2.cuh` / `src/cuda/gemv_iq2.cu` | IQ2_XXS 的 GPU GEMV（后 20 层专家，**提速关键**） |
| `include/expert_stream.hpp` / `src/expert_stream.cpp` | `ExpertStream`：路由专家按 token 流式上 GPU |

### 14.2 接入机制

- `QuantWeight` 新增 `const GpuTensor* gpu` 成员。非空且类型受支持时 `matvec_quant` **自动**走 GPU，
  15 处调用点无需改动。
- `ModelParams` 新增 `gpu_devices`（默认空 = 纯 CPU，保证测试可复现）与
  `gpu_reserved_bytes`（每卡保留量，对应原始需求的「保留显存量」设置）。
- `Transformer` 持有 `GpuWeightStore gpu_store_` 与 `ExpertStream expert_stream_`。
- `MoeWorkspace` 新增 `ExpertStream* expert_stream`，非空时路由专家走 GPU。

### 14.3 实测性能（单卡 40HX）

单次 matvec：

| 操作 | CPU | GPU | 倍数 |
|---|---|---|---|
| Q6_K 5120→1280 | 17.9 ms | 3.84 ms | 4.7× |
| Q6_K 5120→2304 | 32.2 ms | 3.34 ms | 9.6× |
| IQ1_S 5120→2304（单专家） | **82.3 ms** | **0.588 ms** | **140×** |
| LM head 5120→129280 | 2410 ms | 69 ms | 34× |

端到端（40 层，一次前向）：

| 配置 | 耗时 | 提速 |
|---|---|---|
| 纯 CPU | 82.7 秒 | 1× |
| GPU 仅 IQ1_S 专家 | 26.5 秒 | 3.1× |
| **GPU 全部专家（IQ1_S + IQ2_XXS）** | **6.17 秒** | **13.4×** |

logits 一致性：**129,280 / 129,280 逐位相同，argmax 一致**。
单卡常驻 4501 MiB / 281 张量，上传耗时 2.16 秒（一次性）。

**关键教训（本轮最大的发现）**：

`satisfied 3.1×` 到 `13.4×` 之间的差距，全部来自一件事——
`ExpertStream::type_ok` 原先只认 `IQ1_S(19)`。而 V4.1 的 40 层专家并非全同类型：

| 层区间 | gate / up | down |
|---|---|---|
| 0–19 | IQ1_S | IQ1_S |
| 20–29, 35–38 | IQ1_S | **IQ2_XXS** |
| 30–34, 39 | **IQ2_XXS** | **IQ2_XXS** |

所以后 20 层的专家全部回退 CPU（120 次 × 439 ms = 52.7 秒）。
补上 `gemv_iq2_xxs` kernel 后，240/240 次专家前向全部走 GPU，CPU 回退归零。

**诊断方法（可复用）**：`ExpertStream::describe()` 打印 `GPU 专家 N 次 / CPU 专家 M 次`。
若两者都非零，说明有类型没被 `type_ok` 覆盖，直接数 M×时长就是损失。

### 14.4 精度要求：double 累加

所有 GPU kernel 都用 `double` 累加 + `__shared__ double` 归约。

早期用 `float` 累加时，GPU 与 CPU 的点积差 1.2e-4 ~ 5.4e-4，导致端到端 logits
有 129,275 处不同（虽然 argmax 一致）。改 double 后**误差归零**。

诊断线索：**单行反量化误差为 0** 说明位提取正确，问题只在累加。
Q5_K 误差更大是因为 `d*q - m*dmin` 有减法相消。

### 14.5 两个已验证的「反向」结论

1. **F32 的 `gate_inp` 上 GPU 反而更慢**（端到端 26.5s → 39.3s）。
   它只有 384 行，kernel 只发 384 个 block，GPU 占用率太低。
   所以 `gpu_gemv_supported(0)` 返回 true（kernel 存在），但 `moe_forward` **故意不挂 gate_inp**。

2. **`wo_a` 必须按组做子视图**。`attn_output_a` 是 8 组块对角（4096→8192），
   每组只能乘自己那 4096 维输入。整张量 GPU 视图会算错。
   子视图由 `GpuWeightStore::hold_slice_views` 持有——**不能**放在 `AttnWeights` 里，
   因为 `AttnWeights` 会被按值拷贝，`std::vector` 重分配会让指针悬空（踩过）。

### 14.6 剩余瓶颈（6.17 秒的构成）

| 项 | 估算 |
|---|---|
| 专家 H2D（720×3×3 MB，PCIe 2 GB/s） | ~3.0 s |
| 专家 GEMV | ~2.3 s |
| 注意力 40 层（已常驻） | ~0.5 s |
| LM head | 0.08 s |

**专家 H2D 现在是最主要的开销**，因为专家权重不能常驻（107 GiB）。

后续优化方向（按预期收益）：

1. **H2D 与 GEMV 流水线重叠** —— 用 `ExpertMover` 的异步 stream 预取下一个专家，
   理论下限从 `H2D + GEMV` 降到 `max(H2D, GEMV)`，预期省 ~2.3 秒。
2. **专家 L1/L2 缓存** —— 实测同一 token 内 6 个专家不重复，但**相邻 token 复用率高**
   （路由有局部性）。把最近用过的专家留在显存可省重复上传。
   显存剩余 7969-4501 ≈ 3.4 GiB，能装约 1200 个专家张量。
3. **`gpu_matvec` 的缓冲复用** —— 1081 次调用每次都 `cudaMalloc/cudaFree`，
   改成预分配池（`ExpertStream` 已这么做，但 `gpu_matvec` 还没有）。

---

## 15. 【2026-10-25】本轮新增的测试

| 测试 | 项数 | 覆盖 |
|---|---|---|
| `dsv41_qk_test` | 19 | Q6_K/Q5_K GPU GEMV，与 CPU **逐位一致** |
| `dsv41_gpu_store_test` | 20 | 权重常驻、幂等性、GPU matvec 逐位一致、显存预算 |
| `dsv41_compress_test` | 27 | CSA2 压缩路径（compressor/indexer） |
| `dsv41_prefill_test` | 20 | 批量 prefill（`matmul_quant` 与逐个 matvec 逐位一致） |
| `dsv41_engram_fwd_test` | 68 | Engram 前向（门控公式、缓存、合成表） |
| `dsv41_spec_test` | 30 | 投机解码（含 50 组随机用例验证贪心无损） |
| `dsv41_iq2_test` | 7 | IQ2_XXS GPU GEMV + 单行反量化，与 CPU **逐位一致** |

**当前总计：1,048 项通过 / 0 失败**（17 个测试程序）。

---

## 16. 【2026-10-25】GSQ RCO 适配进展

上一版已查明 GSQ-RCO 是 **ISTA DASLab 的非均匀混合精度量化**，不是新张量类型。本轮补充：

- **类型 42** = 53 个张量（48 个 `ffn_down_exps` + 5 个 `ffn_down_shexp`），
  块长**精确为 256 权重 / 72 字节**（用相邻张量偏移差反推，53 个样本一致），
  但**位布局仍未验证** —— 这是适配的阻塞项，必须找 ggml 上游定义或反推。
- 枚举实际缺 **IQ3_S(21)** 和 **IQ1_M(29)**；IQ2_S(22)/IQ4_XS(23) 的块尺寸已在表里、只缺解码器。
- **风险**：现有 IQ1_S/IQ2_XXS 用的是 16 项自定义小网格，**非 ggml 的 1024/256 项表**，
  数值上不等价。补新解码器前必须先定规格。
- 那个 GSQ 文件是 Qwen3.8（qwen4exp 架构，含 ssm_out/ple_conv1d/合并 attn_qkv，
  专家形状 2560×640×512），**补齐解码器也无法直接跑**，需单独立项做新模型适配。

---

## 17. 待办（2026-10-25 第二轮，按优先级）

1. **专家 H2D 与 GEMV 流水线重叠** —— 当前最主要瓶颈，见 §14.6，预期省 ~2.3 秒
2. **专家热缓存** —— 利用 token 间的路由局部性，减少重复上传
3. **`gpu_matvec` 缓冲复用** —— 消除 1081 次 malloc/free
4. **六层调度驱动** —— `tier_scheduler` / `placement` 有实现和测试，
   但 `Transformer` 直接读 mmap，没走调度
5. **GSQ RCO 适配** —— 类型 42 位布局是阻塞项
6. **DSpark** —— GGUF 里无 draft 权重，只能做无 draft 的自投机（`spec_decode.cpp` 已有框架）
7. **L6 网络 range-fetch 后端**
8. **engram 用真实权重验证** —— 需 part5（103 GiB，未下载）

---

## 18. 【2026-10-25 第三轮】六层调度接入 + engram 真实权重

### 18.1 part5 已就位

`E:\dsv41\ud-iq1s\...-00005-of-00005.gguf` 110,595,290,592 字节，GGUF 头正确
（1 个张量 `per_layer_token_embd`，split.no=4）。

**注意**：全部 5 个分片都带 NTFS **Compressed** 属性，`compact /U` 没能取消
（0.2 秒返回，属性未变）。实测 mmap 读速 317 MB/s、随机 144B 读 0.79 ms/次，
暂不影响功能，但取消压缩应能更快。

### 18.2 六层调度：新增 ShardedMoE

文件：`include/sharded_moe.hpp` / `src/sharded_moe.cpp`（22 项测试）

作用：把 `placement`（决定哪个专家放哪层/哪卡）+ `tier_scheduler`（决定搬什么）
装配起来，让上层可以按 `(layer, expert)` 查层级与目标 unit。

**接入方式刻意保守**：`ModelParams::enable_tiering` 默认 **false**，
不开时行为与之前逐字节一致（已验证：开/关 tiering 的 logits 完全相同）。
开之后就能查到真实分层：

```
(layer, expert) -> tier/unit
( 0,  0) -> L1 unit=0     显存常驻
(20,  0) -> L2 unit=-1    内存
(39,  0) -> L5 unit=-1    GGUF
```

**已验证的行为**：

- **变长布局正确识别**：层 0 专家 6,912,000 B；层 20 是 7,649,280 B；
  层 30 是 9,123,840 B —— 与 UD-IQ1_S 的三档实测值完全一致。
- **分层真的生效**：显存给 40 GiB 时 L5 剩 23,064 MiB；给 1 GiB 时 L5 剩 59,805 MiB。
- **拆专家不拆层**：2 个 unit 各分到 285 槽；层 0 内 285 个专家在卡 0、99 个在卡 1。
- **搬运粒度**：每个 CopyTask 的字节 == 该 (layer,expert) 的槽位字节，不拆分。

### 18.3 engram 真实权重验证（重大修正）

**之前假设的张量名是错的**。GGUF 里的实际名字：

| 实际张量 | 形状 | 类型 |
|---|---|---|
| `blk.N.engram_kv.weight` | (6144, 25600) | Q6_K |
| `blk.N.engram_gate.weight` | (5120, 4) | F32 |

**没有** `engram.wkv` / `q_weight` / `k_weight`。官方 `q_weight * k_weight`
只以乘积出现，转换脚本已折叠成一个 `engram_gate`。

`6144 = 24 hash_cols × 256 head_dim`，`25600 = 5120 dim × 5 (hc_mult+1)` —— 完全吻合。

### 18.4 三个实机 bug（都记在这里，避免重蹈）

**bug 1：engram cache 必须给预算，否则吃 103 GiB**

`engram_cache_.attach(base, rows, 0)` 的 `0` 语义是「不限」，
`engram.cpp` 会按 `rows × 144` 分配 buffer，即 **103 GiB**，直接快速失败（0xC0000409）。

修法：`ModelParams::engram_cache_bytes`，默认 1 GiB（约 745 万行 LRU）。

**bug 2：engram_kv 必须挂 GPU，否则 909 ms/次**

| wkv 路径 | 单次注入 |
|---|---|
| CPU 逐行反量化 | **909 ms** |
| GPU（`gemv_q6k`） | **18.9 ms** |

每 token 注入 2 次（层 1、14），CPU 版本吃 1.8 秒。

**bug 3（已澄清，原判断错误）：曾以为 engram 注入没生效**

上一版我写「开/关 engram 的 logits 逐位相同」——**那个结论是错的，是我自己的实验设计错误。**

当时想用 `engram_cache_bytes = 4` 禁用缓存，但 `EngramCache::attach` 里有兜底：

```cpp
if (capacity_bytes_ < kEngramRowBytes) capacity_bytes_ = kEngramRowBytes;
```

容量被抬到 144 字节（1 行），`ready()` 仍为真，所以**两边都注入了**，
logits 自然相同。

正确做法：给 `ModelParams` 加了显式的 `disable_engram` 开关。
用它做 A/B 后结果如下：

| | engram 开 | engram 关 |
|---|---|---|
| logits 范围 | -11.25 ~ **32.63** | -20.47 ~ 13.34 |
| 标准差 | **8.48** | 3.07 |
| argmax | **75** | 29912 |
| 前向 | 7.72 秒 | — |

**全部 129,280 个 logits 都不同，最大绝对差 37.46。engram 确实生效。**

另有一条正面证据（插桩打印，已清理）：

```
[INJCK] layer=1  stream[0]  0.093102 ->  0.039077
[INJCK] layer=14 stream[0] -0.123120 -> -1.519428
```

注入后 `stream` 立即改变，且层 14 的变化幅度是 12 倍。

**遗留的待查点**：engram 开后 logits 标准差从 3.07 涨到 8.48，
放大倍数是否与官方一致，还没有独立参照可对比。
这是「强度是否校准」的问题，不是「有没有生效」的问题。

**教训**：做 A/B 实验时，消融开关必须是**显式且可验证的**。
用「把参数设小」来间接禁用，很容易被库里的兜底逻辑抵消，
而且看起来完全正常——这次差点让我把正确功能误判成 bug。

### 18.5 数值澄清（避免误判）

`dsv41_e2e_test` 用 BOS token 时 top-5 logits 是 32.6/32.6/32.5…（密集聚集），
而用 token 0 时是 13.3/13.2/12.5…（正常分散）。**这只是输入不同，不是 bug。**

另外 `dsv41_e2e_test` 之前一直没设 `gpu_devices`，所以那些 136 秒/token 的数字
是纯 CPU 结果。现已改为默认开 GPU（单卡）。

### 18.6 当前测试基线

**1,078 项通过 / 0 失败**，19 个测试程序。新增：

| 测试 | 项数 | 覆盖 |
|---|---|---|
| `dsv41_sharded_test` | 22 | 六层调度：分层、拆专家、变长布局、搬运粒度 |
| `dsv41_engram_real_test` | 8 | engram 用真实 part5 权重注入 |
| `dsv41_iq2_test` | 7 | IQ2_XXS GPU GEMV 逐位一致 |

实现代码 **12,406 行**（含 5 个 CUDA 文件）。

### 18.7 性能现状

| 配置 | 单步前向 |
|---|---|
| 纯 CPU | ~111 秒 |
| GPU，4 分片（无 engram） | **6.17 秒** |
| GPU，5 分片（engram 缓存禁用） | 8.47 秒 |
| GPU，5 分片（engram 启用） | 8.47 秒 |

5 分片比 4 分片慢约 2.3 秒，来源待查（可能是 engram 的 2 次注入 + 表缓存管理）。

---

## 19. 待办（2026-10-25 第三轮）

1. **校准 engram 注入强度** —— §18.4 bug 3 已澄清「确实生效」，但 logits
   标准差从 3.07 涨到 8.48，放大倍数是否与官方一致待验证
2. **5 分片比 4 分片慢 2.3 秒** —— 定位 engram 相关的额外开销
3. **专家 H2D 与 GEMV 流水线重叠** —— 预期省 ~2.3 秒
4. **把调度真正驱动搬运** —— 现在只做到「能查到分层」，还没按计划搬
5. **GSQ RCO 适配** —— 类型 42 位布局是阻塞项
6. **DSpark** —— 无 draft 权重，只能自投机
7. **L6 网络 range-fetch**
8. **取消分片文件的 NTFS 压缩**
