# CUDA 修复记录

## 问题

CUDA Toolkit 13.3 安装在 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3`，
但**有两个组件缺失**。只补头文件是不够的。

### 缺失 1：`cuda_crt` 的 26 个实体头文件

CUDA 13 改了头文件布局：实体在 `include\crt\`，`include\` 根目录只留转发壳。

```
include\cuda_runtime.h       3,475 B   <- 转发壳，内容是 #include "crt/cuda_runtime.h"
include\crt\                 不存在（或空目录）
include\host_config.h        3,445 B   <- 同样是转发壳
```

编译会失败：

```
fatal error C1083: 无法打开包括文件: "crt/host_config.h"
```

### 缺失 2：`libnvvm` 的 cicc 与 libdevice（更隐蔽）

| 缺失文件 | 后果 |
|---|---|
| `nvvm/bin/cicc.exe` | **nvcc 对任何 .cu 静默失败**，退出码 1，只打一句 `The system cannot find the path specified.`，不给任何诊断 |
| `nvvm/bin/x64/nvvm64_40_0.dll` | 同上 |
| `nvvm/libdevice/libdevice.10.bc` | 链接期缺内建函数 |

**只补 `crt` 头文件的话，会立刻卡在 `cicc` 那个毫无信息的失败上。**

## 修复方式

从 **NVIDIA 官方 redist 清单**下载对应组件的 archive：

```
清单  https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.0.json
组件  cuda_crt-windows-x86_64-13.3.33-archive.zip     (163 KB, 26 个 include/crt/*)
组件  libnvvm-windows-x86_64-13.3.33-archive.zip
```

版本必须与本地 `version.json` 一致（本机 `"cuda_crt": 13.3.73`）。

`include\crt\` 补齐后 26 个文件。关键对比：

| 文件 | 修复前（转发壳） | 修复后（实体） |
|---|---|---|
| `host_config.h` | 3,445 B | **11,644 B** |
| `math_functions.h` | — | 249,755 B |
| `cuda_tile.h` | — | 181,525 B |
| `device_functions.h` | — | 141,516 B |
| `mma.h` | — | 63,456 B |

**注意**：`include\` 根目录的转发壳要保留，它与 `crt\` 里的实体是配套关系，不能只留其一。

## 一个错误的尝试

把 `include\` 根目录的转发壳复制进 `crt\`，形成自引用死循环：

```
crt/host_config.h 里又 #include "crt/host_config.h"
-> fatal error C1014: 包含文件太多: 深度 = 1024
```

**这个做法必须避免。**

## CMakeLists 的两个坑

### 坑 1：`add_compile_options` 会污染 CUDA

```cmake
add_compile_options(/W4 /utf-8)     # 错误
```

参数被塞给所有语言。`nvcc` 不认识，把它们当成输入文件：

```
nvcc fatal : A single input file is required for a non-link phase
```

### 坑 2：给 CUDA 传 `/utf-8` 必须用 `-Xcompiler=`

裸 `/utf-8` 同样会被 nvcc 当绝对路径输入文件。
但 CUDA 源码里有中文注释，在 `chcp 936` 下不传 `/utf-8` 会出问题
（`#pragma execution_character_set("utf-8")` 不解决预处理阶段的行延续）。

**正确写法**：

```cmake
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  # CUDA：只转交 /utf-8，不加 /W4
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()
```

### 坑 3：`enable_language(CUDA)` 不创建导入目标

它只填充编译器和库路径变量，**不创建 `CUDA::cudart`**。
缺了 `find_package` 会报：

```
Target dsv41_cuda links to CUDA::cudart but the target was not found
```

必须显式：

```cmake
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
```

## 源文件的编码损坏

`iq1s.cuh` / `iq1s.cu` 曾被 PowerShell 的 `Set-Content -NoNewline` 破坏：
注释行的换行符丢失，导致

```cpp
// 用 alignas(2) 而非 1  struct alignas(2) BlockIQ1S {
```

结构体声明被注释吞掉，编译报 `BlockIQ1S is undefined`。

已用 Python 以 UTF-8 无 BOM + CRLF 重写，并加了字节级校验。

**教训**：中文注释文件不要用 `Set-Content -NoNewline` 做文本替换。
用 Python 的 `io.open(..., newline='')` 显式控制换行。

## 验证结果

```
nvcc 编译最小 .cu        exit=0
CMake 识别 CUDA 编译器    C:/.../v13.3/bin/nvcc.exe
CUDA 架构                 75 (sm_75，对应 compute_cap 7.5)
构建产物                  9 个 exe 全部生成
```

实测输出：

```
=== CUDA kernel 自检 ===

[设备] 可见 2 个
  GPU0  NVIDIA CMP 40HX  SM 7.5  7.8 GiB  34 SMs
  GPU1  NVIDIA CMP 40HX  SM 7.5  8.0 GiB  34 SMs

[反量化位级对照]   <- 设备 vs 主机参考，逐位一致
[GEMV 数值对照]     <- 相对误差 < 1e-3

=== 8 passed, 0 failed ===
```

## 已知隐患

这是**手工复刻的散件安装**，不是官方安装器跑出来的。

`CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES` 是**空**的（正规安装会含 `lib/x64`），
所以 `find_package(CUDAToolkit)` 能工作但比标准安装脆弱。
**重装 CUDA 或升级 CMake 后需要重新验证。**

想彻底确认，最干净的做法是跑一遍官方安装器的「修复」。

## 构建命令

```powershell
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3'
$env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"   # bin\x64 也要，DLL 在子目录
$env:CUDA_PATH = $cuda

cmd /c "cd /d `"$env:LOCALAPPDATA\Temp\dsv41build`" && call `"D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON && cmake --build build"
```
