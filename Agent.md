# Potato Inference Engine (PIE) · 土豆推理引擎

一个从零手写的 **C++/CUDA** 大模型推理引擎，目标是在**消费级/矿卡硬件**上跑得动
**DeepSeek-V4.1-Flash-1017** 这类 200+ GiB 的超大稀疏模型。

不含 Python、不依赖 llama.cpp，所有 kernel、调度、存储分层都是自研。

---

## 名字

| | |
|---|---|
| 英文全名 | **Potato Inference Engine** |
| 英文简称 | **PIE** |
| 中文 | **土豆推理引擎** |

> 「土豆」= 用土豆级的硬件（两张 8 GiB 矿卡 + 大内存）去跑一个 200 GiB 的模型。

---

## 当前状态

```
模型：GSQ-RCO IQ2_XS（4 分片 144.56 GiB）+ Engram 表 103 GiB（独立文件）
速度：1.04 s/token = 0.96 tok/s（平均，双卡）
质量：PPL 156.8（关 engram）—— 引擎史上最好
自检：9 passed 0 failed
```

### 速度演进

| 阶段 | s/token | tok/s |
|---|---|---|
| 会话起点 | 2.24 | 0.446 |
| 池异步化 + 双卡 4:2 | 0.83 ~ 1.04 | 0.96 ~ 1.21 |

### 目标

**2 tok/s → 5 → 10**。当前 0.96。

---

## 架构要点

### 六层存储

| 层 | 介质 | 状态 |
|---|---|---|
| **L1** | 显存 + CPU L1/L2/L3 | 显存已用；CPU 缓存按 socket 独立 |
| **L2** | RAM（256 GB，**统一池**，不按 NUMA 分区） | 已实现，含 Engram 缓存预算公式 |
| L3 | Optane 虚拟内存 | 未做 |
| L4 | SSD 虚拟 Optane | 未做 |
| **L5** | GGUF 冷存 | Engram 表 103 GiB 事实上在此 |
| L6 | 网络 HTTP/FTP/WebDAV | 未做 |

用户判断：**一、二、五层才是关键**。

### 关键设计决策（都有实测支撑）

- **专家拆到不同卡，不是层拆**。双卡按 PCIe 带宽 **4:2** 分工（卡0 x16 5.6 GB/s、卡1 x8 3.0 GB/s）
- **role-based**：低带宽卡放共享专家 / Dense / Attention 常驻，剩余显存做热专家常驻；高带宽卡放流式专家
- **常驻池槽 3 MiB**（一个专家的 gate+up+down 正好 8.70 MiB = 3 槽，4 MiB 槽会浪费 38%）
- **Engram 缓存预算 = 可用内存 − (其它 + 专家) − 保留**。限制**小**反而两边都快：
  engram 45.7→2.3 ms、experts 1638→655 ms
- **一个专家不跨 NUMA 节点**（L1–L3 按 socket 独立，L2 内存统一）

---

## 已验证的负结论（别再试）

| 方向 | 结论 |
|---|---|
| **RT Core × Attention 稀疏 KV** | BVH 慢 8.9~44.5× |
| **RT Core × MoE 路由** | 0/73 节点可剪，MAC ×1.188，慢 21~22× |
| **RT Core × Engram 查表** | 没有搜索空间（slack 16,000,057×），2 次 launch 就输给 CPU |
| **双缓冲流水线（单卡 ping-pong）** | 串行 9.2 ms vs 流水线 15.6 ms，**慢 1.7×** |
| **llama.cpp + GPU 卸载** | 比纯 CPU 慢 5.3×（217 GiB 模型 → 122 个 graph split） |

共同规律：**RT Core 只有 ray-triangle / ray-AABB 求交，而这个引擎的稀疏结构都是索引/打分问题。**

---

## 构建

```powershell
# 镜像到本地临时目录（NAS 上直接构建太慢）
robocopy cpp $env:LOCALAPPDATA\Temp\dsv41build /E /XD build

cd $env:LOCALAPPDATA\Temp\dsv41build
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON
cmake --build build --target dsv41_e2e_test
```

> **改任何头文件后必须删 `build/` 全量重建。**
> 原因已查明：ninja 靠解析 MSVC 的 `/showIncludes`，它只认英文
> `Note: including file:`，而中文 VS 输出 `注意: 包含文件:` —— **头文件根本不在依赖图里**。
> 这也是历史上反复出现 `0xC0000005`（偏移 0x1ddcc）的成因。

## 运行

```powershell
$env:DSV41_GPUS='0,1'      # 注意是 GPUS，不是 GPU（写错会静默全走 CPU）
$env:DSV41_MAX_SEQ='512'
dsv41_e2e_test.exe <4个主模型分片> <Engram 表分片> --gen 16
```

---

## 命名说明（重要）

产品名已改为 **Potato Inference Engine (PIE)**，但以下**内部标识保持不变**
（改名会一次性破坏大量脚本和历史文档）：

- CMake 目标：`dsv41_core` / `dsv41_cuda` / `dsv41_e2e_test` …
- 环境变量：`DSV41_*`
- C++ 命名空间：`dsv41`
- 目录：`cpp/`、`%LOCALAPPDATA%\Temp\dsv41build`

---

## 文档

| 文档 | 内容 |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | 模块与数据流 |
| [HANDOVER.md](docs/HANDOVER.md) | 总交接（47 KB，最全） |
| [TESTING-CONVENTION.md](docs/TESTING-CONVENTION.md) | **测速纪律（必读）** |
| [ENV-2026-11-22.md](docs/ENV-2026-11-22.md) | 环境陷阱（PCIe/Unlocker/页缓存/绑核） |
| [ENGRAM-RTCORE-REPORT.md](docs/ENGRAM-RTCORE-REPORT.md) | RT Core × Engram 负结论 |
| [MOE-ROUTE-RTCORE-REPORT.md](docs/MOE-ROUTE-RTCORE-REPORT.md) | RT Core × MoE 路由负结论 |
| [ALIGN-2026-11-15.md](docs/ALIGN-2026-11-15.md) | 与官方/llama.cpp 的对齐记录 |
| [HANDOVER-2026-11-22-CPU.md](docs/HANDOVER-2026-11-22-CPU.md) | CPU 作为第三算力的现状 |

---

## 致谢与免责

模型权重来自上游（DeepSeek-V4.1-Flash-1017 的 IQ1_S / GSQ-RCO 量化版），
本项目只做推理引擎，不重新分发权重。

所有性能数字都在**本机特定硬件 + 特定页缓存状态下**测得，
测量纪律见 [TESTING-CONVENTION.md](docs/TESTING-CONVENTION.md)：
**页冷/页热差 900 倍，必须连跑取平均并注明状态。**
