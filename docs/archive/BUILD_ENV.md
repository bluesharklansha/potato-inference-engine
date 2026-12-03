# DSV41 引擎 —— 编译环境安装清单

> ## ⚠️ 历史文档（2026-10 的一次性装机记录，**不再维护**）
>
> 这份清单是当初给**一台什么都没有的机器**从零装工具链时写的。里面的
> 「本机现状」「预期输出」「路径」都已过期，**不要照着排错**。以
> [BUILD.md](BUILD.md) 和 [COMPATIBILITY.md](COMPATIBILITY.md) 为准。
>
> 已知过期/错误的地方（2026-11-29 复核）：
>
> | 本文写的 | 实际 |
> |---|---|
> | 「无任何 C++ 编译器、无 CUDA Toolkit」 | 早已装好（见下） |
> | 驱动 `581.94` | `621.14` |
> | CUDA 在 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.x` | 装在 **`D:\CUDA\v13.3`**（13.3.73） |
> | MSVC 在 `D:\VS\BuildTools`（本文默认指向 x86 的 BuildTools） | 两处都有可用 vcvars：`D:\VS\BuildTools` 与 `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |
> | 生成器用 `Visual Studio 17 2022`、产物在 `build\Release\` | 实际用 **Ninja**，产物直接在 `build\` |
> | 「对照 `/tools/verify.py` 的结果」 | **仓库里没有任何 Python**，`verify.py` 不存在；对照用 `dsv41_verify.exe` |
> | CUDA 组件里勾选 `Libraries`（「cuBLAS 等，后续 kernel 可能用」） | 本引擎**零外部依赖**，不用 cuBLAS / cuDNN |
>
> 保留这份文档的价值只剩一个：当时的**安装步骤与勾选项**（第 2、3 节）对
> 一台裸机仍有参考意义。

> 原始说明：目标：让 `<repo>\cpp` 的代码能被编译验证。本清单按顺序执行即可，
> 全程约 40–60 分钟（含下载）。

---

## 0. 现状核查

安装前先确认起点，避免重复装或装错。

```powershell
# 逐个确认是否已存在（预期全部"未找到"）
foreach ($t in 'cl.exe','nvcc.exe','cmake.exe','ninja.exe') {
    $r = Get-Command $t -ErrorAction SilentlyContinue
    if ($r) { "OK   $t -> $($r.Source)" } else { "NONE $t" }
}
```

```powershell
# 确认显卡与驱动（决定 CUDA 版本上限）
nvidia-smi --query-gpu=index,name,driver_version,compute_cap --format=csv
```

本机预期输出：

```
index, name, driver_version, compute_cap
0, NVIDIA CMP 40HX, 581.94, 7.5
1, NVIDIA CMP 40HX, 581.94, 7.5
```

**关键判断**：
- `compute_cap 7.5` = Turing 架构 → CMake 里 `CUDA_ARCHITECTURES` 必须含 `75`
- `driver_version 581.94` → 支持 CUDA 13.x
- 两块 CMP 40HX 的 pcie.link.max 可能被锁在 Gen1，这不影响编译，只影响运行性能

---

## 1. 磁盘空间确认

```powershell
[System.IO.DriveInfo]::GetDrives() |
    ForEach-Object {
        "{0} free={1}GB total={2}GB" -f $_.Name,
            [math]::Round($_.AvailableFreeSpace/1GB,1),
            [math]::Round($_.TotalSize/1GB,1)
    }
```

需要空间估算：

| 组件 | 磁盘占用 |
|---|---|
| VS Build Tools 2022（仅 C++ 工作负载） | 2.5 – 3.5 GB |
| CUDA Toolkit 13（仅 CUDA 组件） | 3.0 – 4.0 GB |
| 编译产物 `cpp/build` | < 200 MB |
| **合计** | **约 7 GB** |

本机 `C:` 剩余 162 GB，充足。**不要装到 `F:`（NAS 网络盘）**，编译时会产生大量小文件 IO，走网络会慢到不可用。

---

## 2. Visual Studio Build Tools 2022

### 2.1 下载

直链（官方，无需登录，约 4 MB 引导程序）：

```
https://aka.ms/vs/17/release/vs_BuildTools.exe
```

存到本地任意目录，例如 `C:\Temp\vs_BuildTools.exe`。

### 2.2 图形界面安装（推荐）

双击运行，在安装程序里：

**「工作负载」标签页 → 勾选一项：**

- ☑ **使用 C++ 的桌面开发**（Desktop development with C++）

**「单个组件」标签页 → 确认以下被勾选**（勾了工作负载后通常已自动包含，需核对）：

| 组件名 | 是否必需 | 说明 |
|---|---|---|
| MSVC v143 - VS 2022 C++ x64/x86 生成工具（最新） | ☑ 必需 | 编译器本体 `cl.exe` |
| Windows 11 SDK（10.0.22621.0 或更新） | ☑ 必需 | Windows 头文件与库 |
| C++ CMake tools for Windows | ☐ 可选 | 系统已装 CMake 可跳过 |
| MSVC v143 - VS 2022 C++ ARM64 生成工具 | ☐ 不需要 | 只做 x64 |
| C++/CLI 支持 | ☐ 不需要 | — |
| C++ 分析工具 | ☐ 不需要 | — |
| 适用于 Windows 的 C++ Clang 工具 | ☐ 不需要 | — |

**「安装位置」标签页：**

保持默认 `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`
（若改路径，步骤 5.1 要跟着改）

**语言**：中文或英文均可，不影响编译。

点击「安装」，等待完成，**重启系统**。

### 2.3 命令行静默安装（备选）

如果不想点界面，用这条（需管理员 PowerShell）：

```powershell
$url  = 'https://aka.ms/vs/17/release/vs_BuildTools.exe'
$dest = 'C:\Temp\vs_BuildTools.exe'
New-Item -ItemType Directory -Path 'C:\Temp' -Force | Out-Null
Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing

Start-Process -FilePath $dest -Wait -ArgumentList @(
    '--quiet', '--wait', '--norestart',
    '--add', 'Microsoft.VisualStudio.Workload.VCTools',
    '--includeRecommended'
)
```

静默安装完成后同样需要重启。

### 2.4 验证

**重启后**，新开一个 PowerShell：

```powershell
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where.exe cl.exe
cl.exe 2>&1 | Select-Object -First 3
```

预期：

```
cl.exe 路径类似：
C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.xx.xxxxx\bin\Hostx64\x64\cl.exe

版本输出首行：
用于 x64 的 Microsoft (R) C/C++ 优化编译器 19.xx.xxxxx 版
```

若 `where.exe cl.exe` 找不到：
- 检查是否装到了 `Community` / `Professional` 目录 → 步骤 5.1 需改路径
- 确认工作负载确实勾选成功（重新运行安装程序 → 修改）

---

## 3. CUDA Toolkit 13

### 3.1 下载

官方下载页：

```
https://developer.nvidia.com/cuda-downloads
```

选择路径：

| 选项 | 选择 |
|---|---|
| Operating System | Windows |
| Architecture | x86_64 |
| Version | 11 |
| Installer Type | **exe (local)** ← 选这个，别选 network，网络安装容易中途失败 |

文件名形如 `cuda_13.x.x_win11.exe`，约 3 GB。

### 3.2 安装

运行安装程序，两个关键点：

**① 安装类型选「自定义（高级）」，不要选「精简」**

**② 组件勾选清单：**

| 组件 | 勾选 | 原因 |
|---|---|---|
| CUDA → Development → **Compiler** | ☑ | `nvcc.exe` |
| CUDA → Development → **Runtime** | ☑ | `cudart` 库 |
| CUDA → Development → Libraries | ☑ | cuBLAS 等，后续 kernel 可能用 |
| CUDA → Documentation | ☐ | 省空间 |
| **Visual Studio Integration** | ☐ **取消** | 我们只装了 Build Tools 没有 IDE，这一项会去找 VS 并可能装失败 |

安装路径保持默认：

```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.x
```

### 3.3 验证

```powershell
nvcc --version
```

预期：

```
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Cuda compilation tools, release 13.x, V13.x.xx
```

若 `nvcc` 找不到，手动补环境变量（**新开终端**才生效）：

```powershell
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0'
[Environment]::SetEnvironmentVariable('CUDA_PATH', $cuda, 'Machine')
$old = [Environment]::GetEnvironmentVariable('Path','Machine')
if ($old -notlike "*$cuda\bin*") {
    [Environment]::SetEnvironmentVariable('Path', "$old;$cuda\bin", 'Machine')
}
```

（把 `v13.0` 换成实际目录名，`Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'` 可查）

---

## 4. CMake 确认

系统已有 `C:\Program Files\CMake\bin\cmake.exe`，只需确认版本够：

```powershell
cmake --version
```

要求 **≥ 3.20**（`CMakeLists.txt` 里 `cmake_minimum_required(VERSION 3.20)`）。

若版本过低，升级：

```powershell
winget install --id Kitware.CMake --elevate
```

---

## 5. 与本项目的对接

### 5.1 确认 Build Tools 实际路径

```powershell
Get-ChildItem 'C:\Program Files (x86)\Microsoft Visual Studio\2022' -Directory |
    Select-Object -ExpandProperty Name
```

预期输出 `BuildTools`。若是 `Community` 等，记下名称，我改 CMake 生成器参数。

### 5.2 确认 CUDA 实际路径

```powershell
Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory |
    Select-Object -ExpandProperty Name
```

预期形如 `v13.0`。

### 5.3 生成并编译（我来执行，供参考）

```powershell
cd '<repo>\cpp'
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

产出：

```
cpp\build\Release\dsv41_verify.exe
```

### 5.4 运行验证

```powershell
cd '<repo>\cpp'
.\build\Release\dsv41_verify.exe --quant UD-IQ1_S
```

预期输出与 `/tools/verify.py` 的结果一致（槽位守恒 15360、GPU 优先填满、CPU 单元均衡）。

---

## 6. 排错速查

| 症状 | 原因 | 处理 |
|---|---|---|
| `cmake` 报 `No CMAKE_CXX_COMPILER could be found` | Build Tools 未装或未重启 | 重跑步骤 2.4 验证 |
| `cl.exe` 已找到但 CMake 仍报错 | CMake 缓存了错误配置 | 删 `cpp\build` 重来 |
| `nvcc` 找不到 `cl.exe` | 先跑了 nvcc 后跑 vcvars，顺序反了 | 先 `vcvars64.bat` 再 `nvcc` |
| CUDA 安装卡在 "Visual Studio Integration" | 没取消该组件 | 取消勾选重装 |
| 编译报 `C++20` 不支持 | MSVC 版本过旧 | 更新 VS Build Tools |
| 链接报 `cudart.lib` 缺失 | CUDA_PATH 未设置 | 步骤 3.3 补环境变量 |

---

## 7. 装完后请回传

运行下面这条，把完整输出贴回来，我据此配置 CMake 并开始编译修错：

```powershell
Write-Host "=== CPU ==="; Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' | Select-Object -ExpandProperty ProcessorNameString

Write-Host "=== BuildTools ==="
$bt = 'C:\Program Files (x86)\Microsoft Visual Studio\2022'
if (Test-Path $bt) { Get-ChildItem $bt -Directory | ForEach-Object Name } else { 'NOT FOUND' }

Write-Host "=== cl.exe ==="
& "$bt\BuildTools\VC\Auxiliary\Build\vcvars64.bat" 2>$null | Out-Null
where.exe cl.exe

Write-Host "=== CUDA ==="
Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -ErrorAction SilentlyContinue |
    ForEach-Object Name
nvcc --version

Write-Host "=== CMake ==="
cmake --version | Select-Object -First 1

Write-Host "=== GPU ==="
nvidia-smi --query-gpu=index,name,compute_cap,pcie.link.gen.current,pcie.link.width.current --format=csv
```

---

## 附：为什么需要这些

| 组件 | 为什么不能省 |
|---|---|
| MSVC `cl.exe` | 引擎核心是 C++20 代码，`std::span` 语义、`constexpr` 计算都依赖现代 MSVC |
| CUDA `nvcc` | 后续 `src/cuda/*.cu`（三值/IQ 反量化 kernel、专家缓存、MLA 注意力）必须用它编译 |
| CMake ≥ 3.20 | 项目用 `CMakeLists.txt` 组织，3.20 才稳定支持 `CUDA_ARCHITECTURES` 属性 |

**不需要**：Visual Studio IDE、.NET 开发工作负载、Windows 桌面开发工作负载、Git。
