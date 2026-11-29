# Potato Inference Engine (PIE) — alpha

DeepSeek-V4.1-Flash-1017 的**专用**推理引擎，附带一个 OpenAI 兼容的 HTTP 服务。

> **这是 alpha。**
> 接口只实现了 OpenAI 的**最小集合**（见 §4，不是完整兼容）；
> 只有 Windows 单机、单请求串行、**没有鉴权**；
> 只在作者的机器上验证过。不要用于生产。

- C++20 + CUDA，**零外部依赖**（不用 cuBLAS / cuDNN / Python / 包管理器）
- 许可：**AGPL-3.0-only**（见 [LICENSE](LICENSE)）；第三方材料见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

---

## 1. 环境要求

| 项 | 要求 |
|---|---|
| OS | Windows x64（**唯一验证过的平台**；POSIX 分支存在但从未编译验证） |
| CPU | **必须 AVX2 + FMA**（编译期写死 `/arch:AVX2`，没有 AVX2 编不过） |
| GPU | NVIDIA，sm_75 及以上；CUDA 13.x 已移除 sm_60/61/62，要 Pascal 需 CUDA ≤ 12.8 |
| 工具链 | MSVC 19.4x（C++20）、CUDA Toolkit 13.x、CMake ≥ 3.20、Ninja |
| 内存 | 模型以 mmap 打开、专家按需读取，**不要求内存装得下整个模型**；但内存/显存越紧，越依赖磁盘与网络带宽 |

作者实测环境：MSVC 19.44 / CUDA 13.3.73 / CMake 4.4 / 2× NVIDIA CMP 40HX（compute_cap 7.5）。

---

## 2. 构建

### 2.1 一键（推荐）

```cmd
cpp\build.cmd
```

它会自己找 `vcvars64.bat`（`VCVARS_OVERRIDE` → `vswhere.exe` → 常见安装路径），
把源码同步到本地临时目录（默认 `%LOCALAPPDATA%\Temp\pie-build`，可用 `PIE_BUILD_DIR` 改），
配置 + 编译 + 跑自检。

> 工作区在 UNC 路径（`\\nas\...`）上时必须用这条：CMD 不支持 UNC 作为当前目录。

### 2.2 手工

```powershell
cd cpp

# 需要一个能看到 cl.exe 和 nvcc 的环境：
#   「x64 Native Tools Command Prompt for VS 2022」，或先执行 vcvars64.bat

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

产物：`cpp/build/pie_server.exe`、`dsv41_test.exe`、`dsv41_verify.exe`。

### 2.3 架构选择

默认由 `nvidia-smi --query-gpu=compute_cap` 自动探测；也可以显式指定：

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_CUDA_ARCH="75"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_CUDA_ARCH="61;75"   # 需 CUDA <= 12.8
```

请求的架构不被当前 nvcc 支持时会**剔除并告警**（例如 CUDA 13 下传 `61;75` 只保留 75）；
值非法（如 `abc`）或全部不支持时配置阶段直接报错退出。

---

## 3. 运行

```powershell
# 必须告诉引擎用哪几张卡：不设 DSV41_GPUS 就是纯 CPU，慢上百倍
$env:DSV41_GPUS = "0,1"

.\cpp\build\pie_server.exe D:\models\dsv41-00001-of-00004.gguf `
                           D:\models\dsv41-00002-of-00004.gguf `
                           D:\models\dsv41-00003-of-00004.gguf `
                           D:\models\dsv41-00004-of-00004.gguf `
                           --port 8080 --host 127.0.0.1 --max-seq 2048
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--port` | 8080 | 监听端口 |
| `--host` | 127.0.0.1 | 监听地址；`0.0.0.0` 开放局域网（**alpha 没有鉴权，谨慎**） |
| `--max-seq` | 2048 | 上下文长度 |
| `--webui` | `webui` | WebUI 静态资源目录 |
| `--model-id` | `pie` | 对外暴露的模型名 |

常用环境变量：

| 变量 | 说明 |
|---|---|
| `DSV41_GPUS` | **必填**，如 `0,1`。写成 `DSV41_GPU` 不报错但会被静默忽略（日志里没有 `[INFO] 使用 GPU` 就是没生效） |
| `DSV41_RESIDENT_MB` | 每卡常驻池大小（MiB） |
| `DSV41_ZONE_M` | 常驻池分区（0 = 不分） |
| `DSV41_ENGRAM_RESERVE_GIB` | Engram 缓存预留量（GiB） |

并发：**单请求串行**。同时发两个请求会排队。

---

## 4. OpenAI 兼容接口

**实现的是最小集合**，不是完整兼容：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/models` | 模型列表（只有一个） |
| GET | `/v1/models/{id}` | 单个模型；id 不匹配返回 404 JSON |
| POST | `/v1/chat/completions` | 对话；支持 `stream=true`（SSE） |
| POST | `/v1/completions` | 文本补全（**仅非流式**） |
| GET | `/health`、`/v1/health` | 健康检查 |
| GET | `/v1/pie/stats` | 引擎侧速度统计（WebUI 用） |
| GET | `/` | WebUI |

**没有实现**：`/v1/embeddings`、`/v1/responses`、function calling / tools、
结构化输出（`response_format`）、`n > 1`、多模态输入、`logprobs`、鉴权校验。

`Authorization` 头**不校验**（任何 key 都能通过），便于本地直连。

### 调用示例

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"pie","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

# 非流式
print(client.chat.completions.create(
    model="pie", messages=[{"role": "user", "content": "你好"}]).choices[0].message.content)

# 流式
for chunk in client.chat.completions.create(
        model="pie", messages=[{"role": "user", "content": "你好"}],
        max_tokens=64, stream=True):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### 已实现的请求字段

`messages`（`content` 可为字符串或 `[{type:"text",text:...}]` 数组）、`temperature`、`top_p`、
`top_k`（非标准扩展）、`repetition_penalty`（非标准扩展）、`max_tokens` /
`max_completion_tokens`、`stop`（字符串或数组）、`seed`、`stream`。

### 响应

- `chat.completion`（含 `usage`）与 `chat.completion.chunk`（SSE，首块带 `role`，结尾 `data: [DONE]`）
- `text_completion`（含 `usage`）
- 错误统一为 `{"error":{"message":...,"type":...,"code":...}}`

---

## 5. 自证（不需要模型、不占 GPU）

```powershell
# 核心逻辑自检
.\cpp\build\dsv41_test.exe
#   预期末行：=== 150 passed, 0 failed ===

# 放置 / 分层 / 预取预算的可行性验证（纯模拟，不需要权重文件）
.\cpp\build\dsv41_verify.exe --quant UD-IQ1_S
```

两个都在秒级完成，不加载模型、不占显存。仓库里不带别的诊断工具。

---

## 6. 性能

作者机器（2× CMP 40HX，PCIe 受限，页热，`--gen 16`）**稳态口径**实测：

```
0.918 s/token  =  1.089 tok/s
```

> 稳态口径 = 取最后一个 `[STAGE] pos=N 总计 X ms`，3 次交替运行取中位数。
> **这不是承诺**：同一配置不同次运行波动很大（专家搬运 420–800 ms），
> 而且两张卡是 PCIe 受限的矿卡。换机器请自己重测，多次取平均并注明页热/页冷。

---

## 7. 已知限制（alpha 的全部清单）

1. **只验证过 Windows x64**。POSIX 分支从未编译。
2. **单请求串行**，没有批处理。
3. **没有鉴权、没有 TLS**。`--host 0.0.0.0` 前请自己想清楚。
4. `/v1/completions` **不支持 `stream=true`**，会返回 400 并提示改用 chat 接口。
5. **不支持纯 CPU 构建**：引擎多处直接调用 CUDA API，`WITH_CUDA=OFF` 编不过。
6. **Pascal（sm_60/61/62）未在真机验证**；CUDA 13 已移除这些架构。
7. 只服务 DeepSeek-V4.1-Flash-1017 这一套架构常量（写死在 `cpp/include/dsv41_config.hpp`），**换模型要改代码**。
8. 模型权重**不在本仓库**，需自行取得授权。

---

## 8. 许可

AGPL-3.0-only。通过网络提供服务时，按 AGPL 第 13 条需向用户提供对应源码
（WebUI 页脚已带「源码」链接；**部署修改版请替换成你自己的仓库地址**）。

量化码本等第三方材料及其 MIT 许可原文见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
