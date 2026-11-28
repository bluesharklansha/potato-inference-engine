# 硬件与软件兼容性

## 一、硬性要求

| 项 | 要求 | 依据 / 说明 |
|---|---|---|
| **CPU** | x86-64，**必须有 AVX2 + FMA** | CMake 写死 `/arch:AVX2`（MSVC）/ `-mavx2 -mfma`（GCC）。`ops/linear/moe_forward/cpu_stream` 全用 `_mm256_*`。**没有 AVX2 编译就过不去** |
| **标准** | C++20（host）/ C++17（CUDA） | `CMAKE_CXX_STANDARD 20`、`CUDA_STANDARD 17` |
| **CMake** | ≥ 3.20 | |
| **GPU** | NVIDIA，**sm_60 起**（代码层面） | 见第二节：代码兼容 Pascal，但**工具链**有限制 |
| **OS** | Windows（实测） | `http_server.cpp` 有 6 处 `_WIN32`；POSIX 兜底已写但**未验证** |

**不需要**：cuBLAS、cuDNN、NCCL、MPI、Python、任何包管理器。
所有 GEMV kernel 手写（IQ1_S / IQ2_XS / IQ2_S / IQ2_XXS / IQ3_XXS / Q5_K / Q6_K / Q8 / MXFP4 / f32）。

---

## 二、Pascal 支持（重点）

### 代码层面：**完全兼容**，实测依据

| 检查项 | 结果 |
|---|---|
| `cp.async`（sm_80+） | **无** |
| `__nv_bfloat16`（sm_80+） | **无** |
| `cluster` / `__grid_constant__`（sm_90） | **无** |
| `wmma` / `mma_sync` / `nvcuda::wmma`（Tensor Core, sm_70+） | **无** |
| `__dp4a`（sm_61+，sm_60 不支持） | **无** |
| FP16 算术（`__half2`/`__hmul2`/`__hfma2`） | **无**（只有一处 `__half2float` 转换） |

用到的 intrinsic 全是 Pascal 已有的：`__shfl`、`__ballot`、`__ldg`、`atomicAdd`、`__half2float`。

> 消费级 Pascal（GTX 1050~1080Ti）的 FP16 吞吐只有 1/64 —— 但引擎的 kernel 不做 FP16 算术，
> 所以**不受影响**。

### 工具链层面：**CUDA 13.x 已经不支持了**

```
nvcc --list-gpu-arch          (CUDA 13.3)
  compute_75  80  86  87  88  89  90  100  103  110  120  121
       ↑ 没有 60 / 61 / 62
```

CUDA **13.0 起移除了 Maxwell / Pascal / Volta**。

**所以要给 Pascal 编译，必须用 CUDA 12.8 或更早的工具链：**

```powershell
# 假设 CUDA 12.8 装在 C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON `
      -DDSV41_CUDA_ARCH=61 `
      -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc"
```

CMake 会自动检查：如果请求的架构不被当前 nvcc 支持，会给出

```
PIE: 当前 CUDA 不支持架构 [61]，已从列表移除。
     若目标是 Pascal（GTX 10xx / P100，sm_60/61/62）……
     CUDA 13.x 已移除这些架构 —— 请改用 CUDA 12.8 或更早的工具链构建
```

而不是编译到一半才失败。

### 驱动要求

- Pascal 卡：驱动 ≥ 441（CUDA 11 起）即可，但**装 CUDA 12.8 工具链**需要驱动 ≥ 525
- Turing 及以上：驱动 ≥ 525（CUDA 12）/ ≥ 580（CUDA 13）

---

## 三、架构配置

```cmake
set(DSV41_CUDA_ARCH "" CACHE STRING "...")   # 留空 = 自动探测
```

优先级：

1. **显式指定**：`-DDSV41_CUDA_ARCH="61;75"`（分号分隔，一个二进制同时支持两代卡）
2. **自动探测**：用 `nvidia-smi --query-gpu=compute_cap` 取本机所有 GPU，去重
3. **兜底**：`61;75`（Pascal + Turing）

实测：
```
-- PIE: 探测到 GPU compute_cap -> CUDA 架构 75
-- PIE: CUDA_ARCHITECTURES = 75
```

多架构会让 `.cu` 编译次数翻倍（本仓库有 10 个 `.cu`），首次构建会明显变慢。

---

## 四、内存容量：任何容量都能跑

### 设计原则

**不假设内存装得下模型。** 模型以 `mmap` 打开，专家权重按需读取：

| 层 | 介质 | 谁在管 |
|---|---|---|
| **L1** | VRAM（常驻池） | 引擎：`ExpertResidentPool`，槽 3 MiB |
| **L2** | RAM（OS 页面缓存） | OS：`mmap` 页，LRU 淘汰 |
| **L3** | Optane 虚拟内存 | OS：页面文件 |
| **L4** | 本地 SSD | OS：`mmap` 回落 |
| **L5** | GGUF 文件 | 就是模型文件本身 |
| **L6** | 网络（UNC / SMB / HTTP 挂载） | OS：远端 range 读 |

**专家权重从哪一层读，由「模型文件放在哪里」决定。** 放在本地 SSD 就是 L4/L5；放在
`\\192.168.1.249\nas\...` 这种 UNC 路径上就是 L6。

### 启动时会打印存储层次报告

```
[TIER] 存储层次报告：
[TIER]   L4磁盘     36.82 GiB  D:\dsv41-gsq\...-00001-of-00004.gguf
[TIER]   L6网络    103.00 GiB  \\192.168.1.249\nas\...-00005-of-00005.gguf
[TIER]   合计 139.82 GiB（1 个网络路径）
[TIER]   模型以 mmap 打开：专家权重按需读取，L1=VRAM 常驻池，L2=OS 页面缓存，
[TIER]   缓存不足时自动回落到上面标注的层，性能下降但不中断
```

### 内存不足时的行为（自动，无需开关）

**① Engram 不缓存**

```
[ENGRAM] 预算：可用 177.5 GiB − 预留 160.0 GiB = 17.5 GiB（表 103.0 GiB，占比 17.0%）
```

预算 = `可用内存 − 预留`，预留默认 160 GiB（专家 + 骨干 + OS）。如果这个余额
**低于 256 MiB**，引擎会：

```
[ENGRAM] 内存不足 -> Engram 不做缓存（预算 1 MiB），
         每次查表直接读存储层（Optane/SSD/GGUF/网络）
```

> 不能把预算设成 0 —— `attach(…, 0)` 的语义是「不限」，会照 103 GiB 整表申请而失败。
> 所以用 1 MiB（约 7000 行），效果等于不缓存。

可用环境变量覆盖：

```powershell
$env:DSV41_ENGRAM_CACHE_GIB='8'      # 直接指定预算
$env:DSV41_ENGRAM_RESERVE_GIB='96'   # 改预留（内存小的机器调小）
```

**② 显存不足时跳过该卡的常驻池**

```
[POOL] dev=1 free=812 MiB slots=96  (显存不足，跳过该卡的常驻池；本卡专家将走 L2/磁盘或 CPU)
```

引擎不会崩，只是该卡的专家会走更慢的路径。

**③ 页缓存被挤掉时**

没有任何开关可以「阻止」——这是 OS 行为。表现就是同一配置在
`experts 655 ms` 和 `experts 1638 ms` 之间跳。**测量时必须连跑取平均并注明页热/页冷。**

### 实测的容量基线

| | 大小 |
|---|---|
| GSQ-RCO IQ2_XS 模型 | 144.56 GiB |
| Engram 表（独立文件） | 103.00 GiB |
| 工作集合计 | 247.56 GiB |
| 本机物理内存 | 256 GiB（可用 194 GiB） |
| 冷/热页性能差 | **900 倍** |

**内存越小，越依赖存储层速度。** 存储实测 190 MB/s（NAS），本地 NVMe 会好一个数量级。

---

## 五、已知不支持 / 未验证

| 情况 | 状态 |
|---|---|
| Linux / macOS | POSIX 分支已写但**从未编译验证** |
| AMD / Intel GPU | 不支持，只有 CUDA 后端 |
| Maxwell（sm_50）/ Volta（sm_70）/ Pascal（sm_60~62） | **代码支持，但需 CUDA ≤ 12.8** |
| sm_100+（Blackwell） | CMake 接受，但未在真机验证 |
| 多机 / 多进程 / 张量并行 | 不支持，单进程 |
| 并发请求 | 单请求串行（引擎单实例） |
| 非 x86（ARM） | 不支持（AVX2） |

---

## 六、换硬件时的检查清单

```powershell
# 1. GPU 架构（留空自动探测；或显式指定）
cmake -B build -DDSV41_CUDA_ARCH="61;75"

# 2. 用哪几张卡（必填，写错会静默纯 CPU）
$env:DSV41_GPUS='0,1'

# 3. 两卡分工（默认按实测带宽自动 4:2）
$env:DSV41_LANE_SPLIT='5:1'

# 4. Engram 缓存（默认按公式；内存小的机器建议直接给小的值）
$env:DSV41_ENGRAM_CACHE_GIB='1'

# 5. 常驻池大小 / 分区
$env:DSV41_RESIDENT_MB='5120'
$env:DSV41_ZONE_M='0'
```

启动后先看三行确认：

```
[INFO] 使用 GPU: 0 1                  ← 有没有真的用上 GPU
[BW] dev=0 5.543 GB/s  dev=1 2.963    ← PCIe 实际带宽（这是速度上限）
[TIER] ...                            ← 专家权重从哪一层读
```
