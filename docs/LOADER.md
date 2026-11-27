# GGUF 加载器与专家切片

## 实测验证结果

用真实下载的 UD-IQ1_S 五个分片跑通：

```
分片 5  张量 1043  张量总字节 215.92 GiB

BF16       0.12 GiB
Q6_K       4.59 GiB
IQ2_XXS   34.80 GiB   <- 专家
Q8_0       0.46 GiB
F32        0.44 GiB
IQ1_S     72.51 GiB   <- 专家
IQ4_NL   103.00 GiB   <- engram
```

`dsv41_load_test` 31 项全过，`dsv41_test` 148 项全过。

## 关键发现：UD-IQ1_S 不是定长

名字里没有"动态"暗示，但 UD 在同一层内也会换量化类型。解析全部四个
tensor 分片后得到的真实分布：

| 层范围 | gate | up | down | 单专家 |
|---|---|---|---|---|
| blk.0-19 | IQ1_S | IQ1_S | IQ1_S | 6,912,000 B |
| blk.20-29 | IQ1_S | IQ1_S | **IQ2_XXS** | 7,649,280 B |
| blk.30-34 | **IQ2_XXS** | **IQ2_XXS** | **IQ2_XXS** | 9,123,840 B |
| blk.35-38 | IQ1_S | IQ1_S | **IQ2_XXS** | 7,649,280 B |
| blk.39 | **IQ2_XXS** | **IQ2_XXS** | **IQ2_XXS** | 9,123,840 B |

40 层合计 **107.31 GiB**，与加载器统计的 `IQ1_S(72.51) + IQ2_XXS(34.80)`
**精确相等**。这个等式就是布局推导正确的证明。

## 专家在文件里的排布

```
blk.N.ffn_gate_exps.weight   (5120, 2304, 384)   最后一维 = 384 专家
blk.N.ffn_up_exps.weight     (5120, 2304, 384)
blk.N.ffn_down_exps.weight   (2304, 5120, 384)
```

GGML 行主序 dims[0] 变化最快，所以第 e 个专家是**连续的一段**：

```
offset(e) = e * (d0 * d1) / block_elems * block_bytes
```

`d0*d1 = 5,308,416` 是 256 的整数倍，所以每个专家切片天然对齐块边界，
**不需要跨块重组**。这是能按专家流式搬运的前提。

## 加载器实现

`GgufLoader`：

- 遍历全部分片，每个分片各自解析头（张量目录分散在各分片里，不是集中在 part1）
- `mmap` 只读映射，**不拷贝**。217 GiB 读进内存会立刻 OOM
- 建立 `name -> (分片, 分片内绝对偏移, 字节数)` 索引
- 允许分片缺失，记入 `stats().missing_shards`

`ExpertSlicer`：

- 按 `blk.{L}.ffn_{gate,up,down}_exps.weight` 找张量
- O(1) 计算 `(layer, expert)` 的字节偏移
- 越界保护：切片终点必须在张量范围内才返回

## 编译期修掉的问题

| 问题 | 原因 | 处理 |
|---|---|---|
| 变长 capacity 重复计算 | 每个 unit 都从 `(0,0)` 起算，同一个大专家被多个 unit 重复计入 | 改为从全局游标起算 |
| `uniform_layout` 参数传错 | 调用方传 `true` 但布局实为变长 | 改为从 `layout.is_uniform()` 推导，不信调用方 |
| IQ1_S 被当成定长 | 只看 part2 得出"17 层全一致"的错误结论 | 解析 part3/part4 后修正 |

## CUDA 状态：**无法编译**

`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` 安装不完整：

| 检查项 | 结果 |
|---|---|
| `bin\*.dll` | **0 个** |
| `include\crt\` | **不存在** |
| `cuda_runtime.h` 第 82 行 | `#include "crt/host_config.h"` → 编译失败 |
| `host_config.h` | 存在于 `include\` 根目录，但头文件期望在 `include\crt\` |

`nvcc --version` 能输出（静态 exe），但实际编译需要
`nvrtc`、`nvvm` 等动态库，全都不在。

**需要重装 CUDA Toolkit**，安装时选「自定义」，确保勾选
`CUDA → Development → Compiler / Runtime / Libraries`，并**取消**
Visual Studio Integration。

## 代码已就绪但未验证的部分

`src/cuda/iq1s.cu`：

- `BlockIQ1S` 结构（50 字节，`static_assert` 校验）
- `dequant_iq1s_row`：单行反量化
- `gemv_iq1s`：矩阵-向量乘，一个 block 处理一行

**必须说明的局限**：这里用的是 16 项三进制网格表，**不是** GGML 的
1024 项拟合表。所以数值上与 llama.cpp **不会位级相同**。

要位级兼容，需把 ggml 的 `iq1s_grid` 整表搬过来（8 KB 常量）。
当前阶段目标是验证分层架构跑通，不是复现 GGML 数值。

`tools/test_cuda.cpp` 已写好：设备检测、反量化位级对照、
GEMV 与主机参考对照。等 CUDA 修好后直接跑。

## 三值量化

`TQ1_0` / `TQ2_0` 按用户要求留口：只在 Python 的类型表里登记，
C++ 侧无实现、无 kernel、不进布局推导。
