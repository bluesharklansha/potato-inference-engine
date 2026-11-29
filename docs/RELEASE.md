# 发布说明

本文是**发布流程**的单一入口：构建、自检、已知限制、如何报 issue。
硬件/工具链的细节在 [COMPATIBILITY.md](COMPATIBILITY.md)，日常构建的踩坑记录在 [BUILD.md](BUILD.md)。

---

## 1. 这是什么

Potato Inference Engine（PIE）是 DeepSeek-V4.1-Flash-1017 的**专用** C++/CUDA 推理引擎：

- 模型架构常量**写死**在 `cpp/include/dsv41_config.hpp`（换模型要改代码，不做运行时探测）
- 专家权重走存储分层（VRAM 常驻池 → 页缓存 → Optane → SSD → GGUF → 网络），
  **不假设内存装得下模型**
- **零外部依赖**：不需要 cuBLAS / cuDNN / NCCL / Python / 任何包管理器

许可 **AGPL-3.0-only**（`LICENSE` 是官方原文，**逐字使用，不要改**）。
第三方材料与归属见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

---

## 2. 支持矩阵

判据只有一条：**在这台机器上真的配置 + 编译 + 跑过**。没跑过的一律写「未验证」。

| 配置 | 状态 | 备注 |
|---|---|---|
| Windows x64 + MSVC + CUDA + Ninja（sm_75） | ✅ 实测编过并跑通 | 本项目的开发配置 |
| 同上，`DSV41_CUDA_ARCH="61;75"` | ✅ 编过 | CUDA 13 会自动剔除 61 并警告 |
| 显式指定不支持的架构（`61` / `999` / `abc`） | ❌ 配置期报错退出 | 这是**设计行为**，不是 bug |
| 纯 CPU 构建 `-DDSV41_WITH_CUDA=OFF` | ❌ 编译失败 | 见 §5 第 1 条 |
| Linux / macOS | ⚠️ 未验证 | POSIX 分支已写但从未编译 |
| Pascal（sm_60/61/62）真机 | ⚠️ 未验证 | 代码层面兼容；工具链需 CUDA ≤ 12.8 |
| Blackwell（sm_100+） | ⚠️ 未验证 | CMake 接受 |
| AMD / Intel GPU、ARM | ❌ 不支持 | 只有 CUDA + x86 AVX2 |

> 性能数字（每 token 秒级、专家搬运毫秒级）**都来自作者单机实测**，双卡 PCIe 带宽
> 波动会让同一配置在很大范围里跳。本文不承诺任何性能指标，只承诺「怎么测、测出了什么」。

---

## 3. 依赖版本（实测）

| 组件 | 版本 | 说明 |
|---|---|---|
| MSVC | 19.44.35207（VS 2022 Build Tools） | 需要 C++20 |
| CUDA Toolkit | 13.3.73 | ≤ 12.8 才能编 Pascal |
| CMake | 4.4.0 | 最低 3.20 |
| Ninja | 随 VS/独立安装 | 或改用 VS 生成器 |
| Windows SDK | 10.0.26100.0 | |
| GPU | 2× NVIDIA CMP 40HX（compute_cap 7.5） | 驱动 621.14 |
| CPU | 需 AVX2 + FMA | CMake 里 `/arch:AVX2`（MSVC）/ `-mavx2 -mfma`（GCC） |

CUDA Toolkit 只需要 Compiler + Runtime；不用 cuBLAS / cuDNN / cccl 之外的任何库。

---

## 4. 构建

### 4.1 推荐：CMake Presets

```powershell
cd cpp

# 需要先让 nvcc / cl 在环境里：
#   从「x64 Native Tools Command Prompt for VS 2022」里启动，或
#   call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

cmake --preset release-cuda          # 架构自动探测本机 GPU
cmake --build --preset release-cuda  # 只编 dsv41_test / dsv41_verify / pie_server

# 其它 preset：
#   release-cuda-multiarch   一个二进制含 sm_61 + sm_75（需 CUDA ≤ 12.8）
#   release-cpu              纯 CPU（见 §5，目前编不过）
#   debug                    Debug + CUDA
#   release-cuda-vs2022      用 VS 2022 生成器（不需要先 call vcvars）
```

产物在 `cpp/build/<preset>/`（已在 `.gitignore` 里）。

### 4.2 一键：`cpp\build.cmd`

```cmd
cpp\build.cmd
```

它会自动找 vcvars（`VCVARS_OVERRIDE` → `vswhere` → 常见路径），把源码同步到
`%LOCALAPPDATA%\Temp\pie-build`（可用 `PIE_BUILD_DIR` 改），配置 + 编译 + 跑自检。

> **工作区在 UNC 路径上（`\\nas\...`）时必须走这条或先复制到本地** ——
> CMD 不支持 UNC 作为当前目录，`\` 会被当成参数分隔符。

### 4.3 手工

```powershell
cd cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release [-DDSV41_CUDA_ARCH="75"]
cmake --build build
```

架构优先级：`-DDSV41_CUDA_ARCH` > `nvidia-smi` 探测 > 回退 `61;75`。
请求的架构不被当前 nvcc 支持时会**警告并剔除**；全都不可用则 `FATAL_ERROR`。

---

## 5. 已知限制

1. **纯 CPU 构建编不过。** 头文件那一层已经解决（`include/cuda/cuda_compat.hpp` 让
   `include/cuda/*.cuh` 在没有 CUDA 头时也能被宿主 `.cpp` 包含），但**源码层还差**：
   - 引擎 4 个：`expert_stream.cpp`(~189 处 CUDA API) / `gpu_weights.cpp`(~128) /
     `expert_resident.cpp`(~53) / `transformer.cpp`(~23)
   - 工具 10 个：`test_expert_resident` / `test_heat_fill` / `test_iq2_gpu` /
     `diag_es_breakdown` / `diag_expert_parts` / `diag_expert_speed` / `diag_gemv_bench` /
     `diag_iq1s_gpu` / `diag_matvec_overhead` / `diag_q5k_check`
   实测 `-k 0` 全量编译：**14 个文件失败**（4 + 10），其余全部通过。
   配置阶段会打印一条明确 WARNING 把这份清单和原因写出来。
   **别把 `WITH_CUDA=OFF` 当可用特性；也不要用 no-op 桩函数糊过去**（编译能过、行为是错的）。
2. **Windows only。** POSIX 分支写在代码里但从未编译验证。
3. **必须给 `DSV41_GPUS`。** 不设就是纯 CPU 推理，慢上百倍。变量名是 `GPUS`（复数），
   写成 `DSV41_GPU` 不报错但会被静默忽略。
4. **没有 `DSV41_LANE_SPLIT` / `DSV41_ENGRAM_CACHE_GIB`。** 旧文档写过，代码从未读取。
   Engram 缓存预算的真实入口是 `TransformerParams::engram_cache_bytes`。
5. **单进程、单请求串行。** 不支持多机 / 张量并行 / 并发请求。
6. **测性能必须多次取平均并注明页热/页冷。** 同一配置在不同次运行间波动极大，
   单次数字没有意义。
7. `DSV41_PREFETCH=1`（投机预取）**实测是负优化**（约 4.5 s/token），默认关闭，
   不要当可用特性宣传。

---

## 6. 发布前检查清单

```powershell
# 在仓库根目录
powershell -ExecutionPolicy Bypass -File scripts/check_release.ps1
```

脚本会检查：敏感项（token / 私钥 / 局域网 IP / UNC / 本机用户名 / 绝对盘符路径）、
必备文件（含 LICENSE 是否 AGPL 原文、行数）、不该入库的东西（权重 / exe / obj /
超大文件）、文档里的悬空引用。输出 `PASS / WARN / FAIL` 并以退出码表示结论。

正式发布前用严格模式，WARN 也算失败：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check_release.ps1 -Strict
```

人工再确认三件事：

- [ ] `LICENSE` 没被改（661 行官方原文，脚本会核）
- [ ] `git status` 干净，`git tag` 打在发布 commit 上
- [ ] 干净 clone 上 `cmake --preset release-cuda && cmake --build --preset release-cuda` 能过
      （**这一步必须在没有历史 build 目录的 clone 里做**，否则本地遗留文件会掩盖问题）

> 脚本文件必须存成 **UTF-8 with BOM**。Windows PowerShell 5.1 会按 GBK 读无 BOM 的
> `.ps1`，中文注释/字符串里的字会被吃掉引号，直接语法错误。

---

## 7. 如何报告 issue

请带上**可复现的最小信息**，缺了这些基本没法排查：

```powershell
# 1. 环境
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
nvcc --version
cmake --version
#   以及 MSVC 版本：cl 2>&1 | Select-Object -First 1

# 2. 架构配置（如果手动指定过）
#   你传的 -DDSV41_CUDA_ARCH 值

# 3. 现象
#   - 哪一步失败：配置 / 编译 / 加载模型 / 推理 / 崩溃
#   - 完整报错原文（不要只贴最后一行）
#   - 是否必现；换 CUDA 版本 / 换架构能否绕开
#   - 模型的分片路径结构与总大小（不要贴完整的 NAS 路径）
```

**贴日志前请先自己过一遍**：不要包含 token、私钥、内网 IP、个人目录路径。
`scripts/check_release.ps1` 的敏感项扫描规则可以直接借用（`1. 敏感项扫描` 一节）。

报告性能问题时额外给出：跑了多少次、是否页热、每个 token 的耗时分布（不是单个最好值）。
