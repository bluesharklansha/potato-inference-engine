# 第三方组件与归属声明

**Copyright (C) 2026 bluesharklansha**

本仓库以 **GNU Affero General Public License v3.0** 发布（`AGPL-3.0-only`，全文见 [LICENSE](LICENSE)）。

> AGPL 第 13 条：如果修改后的程序通过网络向用户提供服务，必须向这些用户提供对应的源代码。
> 因此本仓库的 WebUI 页脚带「源码」链接；**如果你部署了修改版，请替换该链接指向你自己的源码仓库。**

以下是仓库中包含的第三方材料及其许可。它们各自的许可**不因本项目改用 AGPL 而改变**。

---

## 1. llama.cpp / ggml — MIT（兼容 AGPL）

> MIT 是宽松许可，允许再许可（sublicense）；把 MIT 代码并入 AGPL 项目是允许的，
> 条件是保留原有版权与许可声明 —— 即下面这份 ggml 的 MIT 原文必须原样保留。

**上游**：https://github.com/ggerganov/llama.cpp

**本仓库中包含的衍生内容**：

| 文件 | 约大小 | 内容 |
|---|---|---|
| `cpp/include/iq1s_grid_table.hpp` | 117 KB | IQ1_S 2048 项链式码本（`iq1s_grid`） |
| `cpp/include/iq_grids.hpp` | 99 KB | IQ2_XS / IQ2_S / IQ2_XXS / IQ1_S 等码本表 |
| `cpp/src/cuda/iq_grids_cuda.cuh` | 63 KB | `__device__` 版本：**IQ1_S 码本**（`kIQ1SGridCuda[2048][8]`）、**IQ2_XXS 码本**（`kIQ2XXSGridCuda[256][8]`）、**IQ2_XS 符号表**（`kSignsIQ2XSCuda[128]`，对应上游 `ksigns_iq2xs`） |
| `cpp/src/cuda/gemv_iq2xs_grids.inc` | 49 KB | IQ2_XS / IQ2_S / IQ3_XXS 的 CUDA 码本 |
| `cpp/include/iq3xxs_tables.hpp` | 4.9 KB | IQ3_XXS 码本与符号表 |

这些**码本表是逐字节复制**自 `ggml/src/ggml-common.h` 的 `GGML_TABLE_BEGIN(...)` 定义。
码本本身是模型量化格式的一部分（由模型文件决定），不是算法创新；
复制它是为了与上游反量化结果**逐位一致**，这是数值正确性验证的前提。

**另有 2 个诊断工具包含逐行对照的参考实现**（只用于自检，不参与推理）：

- `cpp/tools/diag_q5k_check.cpp` — 对照 `ggml-quants.c` 的 `dequantize_row_q5_K` 等
- `cpp/tools/diag_iq1s_vs_official.cpp` — 对照 `dequantize_row_iq1_s`

**llama.cpp 原始许可**：

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. GGUF 容器格式

GGUF 是 llama.cpp 项目定义的模型容器格式。本仓库只实现读取器
（`cpp/src/gguf_loader.cpp`），未复制格式定义文本。

---

## 3. 模型权重

**本仓库不含任何模型权重。** `*.gguf` / `*.safetensors` / `*.bin`
已在 `.gitignore` 中排除。

本引擎面向 DeepSeek-V4.1-Flash-1017 的若干量化版本，权重版权与许可
由模型发布方决定，与本仓库的 AGPL 许可无关。使用者需自行取得模型授权。

---

## 4. 关于「自研」的界定

本引擎的推理调度、专家流式、存储分层、常驻池、Engram 注入、
attention 实现等**全部为自研**，不链接 llama.cpp 库、不调用其运行时。

唯一的第三方依赖是上述**量化码本数据**与**用于数值对照的参考函数**。
