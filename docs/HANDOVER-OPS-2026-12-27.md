# OPS TUNING 交接 — 2026-12-27（分支 feature/ops-tuning）

状态：**收尾冻结**。等用户把主分支交接完再继续；本分支不再有大改。
工作区：`F:\DSH工作区\推理引擎-ops`（分支 `feature/ops-tuning`，未 push、未合并）。

## 1. 本分支已提交的 commit

| commit | 内容 | 数值对拍 | 真实 e2e（GSQ 4 分片 / 双卡 / --gen 8 / 热态） |
|---|---|---|---|
| `4391659` | attn：常驻线程池 + AVX2 online-softmax（替换每次 spawn 31 线程） | 逐位一致（probe_ops_attn：decode / prefill n=16 / n=200 bad=0） | attn.core 12.55 → 7.17 ms/token |
| `3b67c62` | mhc：compute_mixes 8 列交错 ILP | 逐位一致（probe_ops_mhc exact=1，ref 548 → 220us） | mhc.mix 49~51 → 24~25 ms/token |
| `bdc88a8` | fp8：E4M3 编解码改位运算 + 内联 | 逐位一致（probe_ops_fp8，256 字节 + 2M float + act_quant bad=0） | attn.wo 103 → 59.4 ms/token |
| `4732d9b` | **本次新增** bf16：matvec 权重直通转换（不落 scratch） | 逐位一致（probe_ops_bf16 全部 bad=0，含全部 65536 个 bf16 位型） | moe.route 41.7 → 33.0 ms/token（-21%） |

4732d9b 细节：
- `linear.cpp matvec_quant` CPU 路径对 `type_id==30(BF16)` 用
  `cvtepu16_epi32 + slli32(16)` 在寄存器里转 f32 后直接进原 FMA 点积
  （2 路累加器 / 16 元素步长 / 水平求和顺序 / 标量尾巴与 F32 分支同构），
  不再 dequant_row 写 scratch 再读回。
- 动机：GSQ 模型 `ffn_gate_inp` 是 BF16（384×5120，40 层 157 MB/token），
  而 `gate_matvec_route` 的并行路径只接受 F32 → decode 一直走串行 matvec_quant。
- 探针：`tools/probe_ops_bf16`（参考=旧 dequant_bf16+点积逐字复制）。
  同进程 ABBA：40 层 gate_inp 61.51 → 35.41 ms（1.74×，2.6→4.4 GB/s）。
- 踩坑：探针里参考函数必须先 `#include "simd.hpp"` 才会定义 `DSV41_HAVE_AVX2`，
  否则参考退化成标量单累加器，会误报 1~158 ulp 的「不一致」（已修）。

## 2. 热态 e2e A/B（本次任务 #2，已完成）

脚本：`tools/ops/hot_ab.sh`（先 `gpu_lock.sh wait` 再 ABBA，跑完自动 release）。
基线 `dsv41build-base`（92a38d2）vs ops `dsv41build-ops`（bdc88a8，即前 3 个提交），
GSQ 4 分片、`DSV41_GPUS=0,1 DSV41_TEMP=0 DSV41_MAX_SEQ=512`、`--gen 8`、
`DSV41_STAGE_PROF=1`，进程级 ABBA：`base ops ops base` ×3 = 6+6 次（日志 /tmp/ops-ab2）。

- **e2e 平均每 token（中位）：base 1.165 s → ops 0.97 s（-17%）**
  - base 6 次：1.15 / 1.23 / 1.18 / 0.99 / 1.25 / 1.06
  - ops  6 次：0.98 / 0.89 / 1.00 / 0.90 / 0.96 / 1.14
- 解码文本：正常 `<beginofsentence># 2.5.1:`（base 6 次里有 1 次输出成 `# 2.5.1 `，
  与已知「引擎跨运行不可复现」一致；ops 6 次全部稳定）。
- 分量（STAGE，10 个 decode stage 的平均，中位）：
  | 分量 | base | ops@bdc88a8 |
  |---|---|---|
  | attn 合计 | 188.7 | 134.8 |
  | attn.core | 12.55 | 7.17 |
  | attn.wo | 103.0 | 59.4 |
  | attn.q / rope / comp | 21.5 / 13.2 / 20.8 | 20.2 / 12.9 / 19.8 |
  | moe 合计 | 885.8 | 776.1 |
  | moe.route | 43.2 | 41.7 |
  | moe.experts | 821.9 | 713.6（受页缓存状态主导，噪声大） |
  | mhc.mix | 49~51 | 24~25 |
- 说明：`moe.experts` 的差主要是页缓存/常驻池状态（同配置跨 run 可差 150ms），
  确定性收益看 attn.core / attn.wo / mhc.mix，量级与 probe 一致。

4732d9b 之后（route 单点 e2e，同配置）：
- ops@bdc88a8 6 次 moe.route = 37.1~46.8（中位 41.7）→ 33.8 / 32.1（中位 33.0），-8.7ms/token。
- 这两次 avg_tok 1.12/1.13（比 A/B 的 0.97 高），因为 experts 落回冷页
  （863~886ms vs 714ms），不是回退。解码文本 `<beginofsentence># 2.5.1:` 不变。

## 3. 悬案验证：prefill n=200 的 l2 两次不一致（任务 #3）

命令：`DSV41_VERIFY_PREFILL_BATCH=200 DSV41_ENABLE_S2=1 DSV41_ATTN_BATCH=1
DSV41_CPU_EXPERTS=0 <exe> <4 shards> --gen N`（脚本 `tools/ops/prefill_l2.sh`，日志 /tmp/l2-*.log）。
读数 `[PREFILL-BATCH] mode=batch nb=200 l2=... argmax=...`：

| 配置 | 两次 l2 | 稳定? |
|---|---|---|
| CPU_EXPERTS=0, ATTN_BATCH=1, --gen 1 | 967.33 / 948.22 | 否 |
| CPU_EXPERTS=0, ATTN_BATCH=1, --gen 0（第 1 组） | 967.43 / 955.56 | 否 |
| CPU_EXPERTS=0, ATTN_BATCH=1, --gen 0（第 2 组，同一配置再跑 2 次） | 919.0 / 941.6 | 否 |
（--gen 0 四条：967.43 / 955.56 / 919.0 / 941.6；注：当时想设 ATTNB=0 但环境变量名
 写成了 ATTN，脚本读的是 ATTNB，所以这 4 条实际都是 ATTNB(ATTN_BATCH)=1、CPU_EXPERTS=0。）

**结论：前一个 Agent 的假设（并集 CPU lane 动态分工）不成立** —— `DSV41_CPU_EXPERTS=0`
（日志里已无 `[CPULANE]` 行，40 层 expert 全在 GPU）两次 l2 仍差 ~2%，
argmax 也从 237 变 225。而且 l2 在不同进程间整体漂移（919~967）。

未定位的剩余可能（下一步查）：
- verify 钩子在**同一个进程里跑在前面**的 forward_token/generate 之后（KV/compressor
  状态不是从零开始；compressor_step 已知非幂等）——`--gen 0` 仍非零状态。
- 预填充专家并集/派卡在有/无 S2 时的顺序性、/或跨进程的首次调用差异。
- 建议下一步：加一个「verify-only、跳过前面所有前向」的入口，或比较两次运行的
  `head8` 是否只在某个量级上抖（本轮 head8 差异 0.1~1.0，不像 ulp 级舍入）。

## 4. 下一步优化候选（没做，按收益排序）

1. **gate_inp 并行 route 支持 BF16（预计 -25 ms/token）**：`gate_matvec_route`
   目前只认 `type_id==0`（F32）；把 BF16 加进去（dot 用新的直通转换），并让
   `gate_inp_resident` 按 type 的元素字节数拷 2 字节 bf16，自检对拍 matvec_quant。
   历史 F32 结果：33 → 6.9 ms/token（16 线程）；BF16 只需 157MB/token。
2. **act_quant（fp8 编码）向量化（预计 -10~15 ms/token）**：wo_a 的 act_quant
   现在 ~24ms/token（32768 元素 × 40 层，probe 462us/层）。probe_ops_fp8 可复用。
3. attn.q 20ms / rope 13ms / comp 20ms（BF16 的 compressor/indexer matvec 已被
   4732d9b 覆盖一部分，可再看 STAGE 变化）。
4. CPU lane 的 `cpu_stream_*` / `ops.cpp`（每层 1 个专家，3.8~5.4ms/层/8 线程）。

## 5. 环境 / 复现注意

- 构建：`cmd /c tools\ops\build_ops.bat <targets>`（源树 `dsv41build-ops`，
  `tools/ops/sync_ops.sh <files>` 同步后 `touch`；改头文件必须全量重编）。
  基线 `dsv41build-base` 来自 `ops-base-wt`（92a38d2）的独立构建。
- 探针 target：`ops_probe_attn / ops_probe_mhc / ops_probe_fp8 / ops_probe_bf16`。
- GPU 软锁：`bash tools/ops/gpu_lock.sh wait ops 1800`（或 main 的 gpu_lock.sh），
  脚本已内置 wait+trap release；收工时确认 `gpu_lock.sh status` = 空闲。
- Bash 用 `C:\Program Files\Git\bin\bash.exe`（Cygwin 的 bash 没有 /f 盘）。
- **未跟踪**：`docs/engine-tuning-kit/`（导入的调优方法论参考，未提交）、
  `tools/ops/`（本次及前一 Agent 的探针/脚本，见下条）。
  `tools/ops/` 里的脚本：ab_e2e.sh、hot_ab.sh、run_e2e.sh、run_ops_wait.sh、
  prefill_l2.sh、gpu_lock.sh、sync_ops.sh、build_base.bat、build_ops.bat、
  es_ablate.sh、warm_prof.sh、wo_split.sh、chk_shapes.py、chk_wo_types.py。

---

## 6. 续作（2026-12-27 17:00~18:45，同一分支）

### 6.1 新增提交（均未 push / 未合并）

| commit | 内容 | 数值对拍 | e2e 分量（GSQ 双卡，同构建/热态） |
|---|---|---|---|
| `b7a6018` | route: `gate_inp` 并行 route 支持 BF16（`gate_dot_bf16` 与 linear.cpp 同构；常驻副本按 2B/元素） | probe_ops_route 6 形状 bad=0；引擎自检 `[ROUTE]…type=BF16：逐位一致` | moe.route 33.0 → 8.2 ms/token |
| `3faa906` | act_quant E4M3 量化-反量化 AVX2 融合（amax/clamp/舍入-解码/乘 s；NaN/inf 回退标量） | probe_ops_actq 1M log-uniform+边界 bad=0；probe_ops_fp8 bad=0 | wo_a 45.0 → 24.5 ms/token |
| `111fc43` | attn 热路径 `std::getenv` 缓存（关键：64 头循环里每头一次） | 语义不变（只读 env），输出文本不变 | attn.rope 13.6 → 1.3 ms/token |
| `ce3896c` | fp4(e2m1) AVX2 向量化（中点严格大于 → 平局取小绝对值） | probe_ops_fp4 2.5M+边界 bad=0，8~11x | 单看不显著（comp 主项是 BF16 matvec） |
| `4c82c44` | comp: indexer/compressor 4 个 BF16 matvec 按行并行（CpuLanePool）；压缩侧 RoPE 双槽缓存 | `[COMP] 并行 BF16 matvec 自检：逐位一致`；rope 缓存同参数同 libm | attn.comp 9~10 → 3.1~3.8 ms/token |
| `0fe22c9` | mhc: compute_mixes 24 列按 8 列块分给独立线程池 instance(2) | probe_ops_mhc exact=1（532→138us） | mhc.mix 24 → 14.5 ms/token |
| `8f5d546` | cuda: IQ2_XS/S/IQ3_XXS/IQ2_XXS 网格表 64/32-bit 批量载入（alignas；算术顺序不变） | iq2xs_test 20 passed；L2 误差与基线同值（9.1~9.9e-8） | GPU GEMV：IQ2_XS 1.59x / IQ2_S 1.58x / IQ3_XXS 1.21x / IQ2_XXS 1.49x |

### 6.2 最终热态 e2e A/B（base 92a38d2 vs ops 8f5d546）

`hot_ab.sh`，6+6 中干净无抢占的两对（base_4/5 vs ops_6/7，--gen 8，STAGE pos=7）：

- 总耗时：base 918.5 / 880.5 ms → ops 703.8 / 708.4 ms（中位 899.5 → 706.1，**-21.5%**）；
  平均每 token：1.03/1.01 → 0.82/0.84 s（-18.6%）。
- 分量（base_5 最干净 vs ops_7）：
  attn.rope 12.3 → 1.4，attn.comp 15.2 → 3.5，attn.core 23.5 → 7.1，
  attn.wo 96.5 → 39.3，moe.route 29.7 → 8.1，mhc.mix 50 → 14.8，
  attn.q 19.9 → 20.1（未变），qr 6.9 → 7.2，kv 4.2 → 4.0。
- 同批 base_1/base_8 与 ops_2/3 受主工作区 CPU 抢占（全分量同比例变慢），不计入结论；
  A/B 期间 gpu_lock 正常获取/释放，收工为空闲。
- 输出文本：全部 8 次均为 `<beginofsentence># 2.5.1:`；各 e2e 9 passed 0 failed。

### 6.3 §4 候选进度与负结果

1. gate_inp BF16 并行 route：**已完成**（b7a6018，实测 -24.5ms/token）
2. act_quant 向量化：**已完成**（3faa906，-20ms/token）；fp4 向量化（ce3896c）微基准 8~11x，单看 e2e 不显著
3. attn.q / rope / comp：rope（111fc43，-12.3ms）、comp（4c82c44，-6ms）已做；
   - `attn.q` 20ms（wq_b Q5_K nblk=5）扫 `DSV41_Q5K_SMALL=w4r1/w4r2/w8r1/w8r2`：默认 w2r2 最好
     （w8r1 30.5 vs 默认 20.5ms），**未改**。
   - comp 剩余 3.5ms 主要是 4 个 BF16 matvec + indexer 打分循环；已并行化，再往下要
     GPU attach（会改数值，未做）。
4. CPU lane `cpu_stream_*`：试了多行交错融合（R=2/4/8，逐位一致）——
   R=4/8 因寄存器溢出/指令数**反而慢**（0.81~0.96x），R=2 噪声内；**已回退未提交**。
   结论：这些融合 kernel 已是查表/指令吞吐瓶颈，不是 FMA 延迟；下一步需减少每权重指令数。
   `ops.cpp` rms_norm/swiglu/axpy 已 AVX2，未发现收益点。

### 6.4 仍未做 / 未决

- GPU 专家 H2D（仍是最大项）：`ensure_resident` 的 pageable `cudaMemcpyAsync` 实测
  ~2.3ms/专家（热态）；可试 pinned 暂存 + 双缓冲，但需改 `expert_stream.cpp`/池的流语义
  （历史上有过非法访问事故），本轮未动。
- `attn.wo` 39ms（wo_a 24.5 含 act_quant ~4ms + 8 组 Q5_K gemv；wo_b 15）：
  可试 8 组合成 1 次 batched kernel / 链式 GPU 投影（需改 gpu_weights API 与 header）。
- `attn.core` 7ms：AttnPool 解码小 pos 的唤醒开销；可按有效 key 数动态减线程。
- prefill n=200 的 l2 跨进程不一致（§3）仍未定位；本轮所有改动未动 S2/并集调度。
- 新增工具脚本（本次一并提交）：`chk_comp_types.py`（改为只读 64MB 前缀，避免读满
  4 个 39GB 分片）、`comp_ablate.sh`、`es_gemv_ablate.sh`、`env_sweep.sh`、
  `q5k_sweep.sh`、`iq2xs_test.sh`、`compare_iq2xs.sh`、`build_base_test.bat`。
  探针 target 新增 `ops_probe_actq / ops_probe_fp4 / ops_probe_route`。
