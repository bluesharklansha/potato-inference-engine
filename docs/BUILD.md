# 构建与验证

本机实测可用的构建方式。**不要用 `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`**——那份安装残缺（1.33 GB，无 `cl.exe`）。完整工具链在 `D:\VS\BuildTools`。

## 工具链实况（2026-10-23 实测）

| 组件 | 路径 | 状态 |
|---|---|---|
| MSVC 编译器 | `D:\VS\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe` | ✅ 19.44 |
| vcvars64 | `D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat` | ✅ |
| CUDA | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` | ✅ v13.3.73 |
| CMake | `C:\Program Files\CMake\bin\cmake.exe` | ✅ 4.4.0 |
| Windows SDK | `C:\Program Files (x86)\Windows Kits\10\include\10.0.26100.0` | ✅ |

## 构建

工作区在 UNC 路径上（`\\<lan-host>\nas\...`），CMD 不支持 UNC 作为当前目录，所以先复制到本地再编。

```powershell
$src = '<repo>\cpp'
$tmp = "$env:LOCALAPPDATA\Temp\dsv41build"

# 同步源码
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $tmp -Force | Out-Null
Copy-Item "$src\*" -Destination $tmp -Recurse -Force

# 配置 + 编译
cmd /c "cd /d $tmp && call `"D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

产物：

```
%LOCALAPPDATA%\Temp\dsv41build\build\dsv41_core.lib
%LOCALAPPDATA%\Temp\dsv41build\build\dsv41_test.exe
%LOCALAPPDATA%\Temp\dsv41build\build\dsv41_verify.exe
```

## 自检

```powershell
& "$env:LOCALAPPDATA\Temp\dsv41build\build\dsv41_test.exe"
```

预期：

```
=== DSV41 core self-test ===

[placement]
[prefetch budget]
[prefetch adaptive]
[kv policy]

=== 109 passed, 0 failed ===
```

覆盖：放置容量约束、GPU 优先、L2/NUMA 内存不重复计、预取预算与门限、预取自适应门限、KV 分段。

## 可行性验证

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)   # 中文不乱码
& "$env:LOCALAPPDATA\Temp\dsv41build\build\dsv41_verify.exe" --quant UD-IQ1_S
```

参数：

| 参数 | 含义 |
|---|---|
| `--quant` | `UD-IQ1_S` / `UD-IQ1_M` / `UD-Q2_K_XL` / `Q2_K` / `FP4-native` / `Bonsai-PTQ1_0` / `Bonsai-PQ2_0` |
| `--ram` | L2 + CPU 单元可用内存（GiB），默认 40 |
| `--optane` | L3 傲腾容量（GiB），默认 0 |
| `--ssd` | L4 SSD 缓存容量（GiB），默认 0 |
| `--link` | GPU0,GPU1 链路 GB/s，如 `--link 8,2` |
| `--numa-bw` | 每个 NUMA 节点的内存带宽（GB/s），默认 17 |
| `--l3-mb` | 每节点 L3 容量（MiB），默认 45（E5-2696v3） |
| `--l2-mb` | 每节点 L2 容量（MiB），默认 4.5 |
| `--uniform` | 用均分策略替代优先级 |
| `-v` | 打印调试信息 |

## 本机实测输出（UD-IQ1_S，Gen1 x8）

```
[L1 四个整体]
  unit0  显存  容量   8.00 GiB  带宽  2.00 GiB/s  NUMA0
  unit1  显存  容量   8.00 GiB  带宽  2.00 GiB/s  NUMA1
  unit2  CPU   容量  20.00 GiB  带宽 17.00 GiB/s  NUMA0  L3 45 MiB 可钉 6 槽(0.04%)
  unit3  CPU   容量  20.00 GiB  带宽 17.00 GiB/s  NUMA1  L3 45 MiB 可钉 6 槽(0.04%)

[放置] 优先级 策略
专家槽位 15360（单槽 7.38 MiB）
  L1 热层  7588 槽  54.71 GiB  49.40%
  L5 GGUF  7772 槽  56.03 GiB  50.60%
  unit0  1020 槽  7.35 GiB  占可用 91.92%
  unit1  1020 槽  7.35 GiB  占可用 91.92%
  unit2  2774 槽  20.00 GiB  占可用 100.00%
  unit3  2774 槽  20.00 GiB  占可用 100.00%
```

## 编译期修掉的问题

| 问题 | 原因 | 处理 |
|---|---|---|
| `C4244` int→uint8_t 收窄 | `bits_for` 返回 `{16,16}` 字面量推断为 int | 显式 `uint8_t{16}` |
| `C4100` 未引用参数 | `report_prefetch` 的 `s` 参数暂未使用 | 加 `(void)s` |
| `C4996` sscanf 不安全 | MSVC 弃用 CRT 旧函数 | 改 `strtod` 手动解析 |
| `C4459` kGiB 遮蔽全局 | 局部常量与命名空间常量同名 | 改名 `kGiBFactor` |
| **运行时**：零带宽仍预取 | 预算计算在带宽为 0 时仍用硬上限 | 带宽 ≤0 直接返回空 |

## CUDA 后端

`CMakeLists.txt` 里 `DSV41_WITH_CUDA=OFF`（默认）。`src/cuda/*.cu` **尚未编写**，只是登记。开启方式：

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON
```

需要先把 CUDA 加入 PATH 或在 CMake 里指定 `CUDAToolkit_ROOT`。
