# 服务端：OpenAI 兼容 API + WebUI

这是引擎的**使用脚手架**（区别于 `cpp/tools/` 下那批测试/诊断工具）。

## 快速开始

```powershell
# 1. 构建
robocopy cpp %LOCALAPPDATA%\Temp\dsv41build /E /XD build
cd %LOCALAPPDATA%\Temp\dsv41build
call "D:\VS\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDSV41_WITH_CUDA=ON
cmake --build build --target pie_server

# 2. 运行（必须设 DSV41_GPUS，否则纯 CPU 会慢上百倍）
$env:DSV41_GPUS='0,1'
cd build
.\pie_server.exe <part1.gguf> <part2.gguf> ... --port 8080

# 3. 打开浏览器
start http://127.0.0.1:8080/
```

## 命令行

```
pie_server <part1.gguf> [part2 ...] [选项]

  --port N        监听端口（默认 8080）
  --host H        监听地址（默认 127.0.0.1；0.0.0.0 开放局域网）
  --max-seq N     上下文长度（默认 2048）
  --webui DIR     WebUI 静态资源目录（默认 webui，构建时自动复制到 exe 旁）
  --model-id ID   对外暴露的模型名（默认 pie）
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/models` | 模型列表（OpenAI 格式） |
| POST | `/v1/chat/completions` | 对话；支持 `stream: true` 的 SSE |
| POST | `/v1/completions` | 纯文本补全 |
| GET | `/health` | `{"status":"ok"}` |
| GET | `/v1/pie/stats` | 引擎自己的速度统计 |
| GET | `/` | WebUI |

### 请求参数（`/v1/chat/completions`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `messages` | 必填 | `[{role, content}]`，`content` 支持字符串或 OpenAI 的多段数组 |
| `temperature` | 0.7 | 0 = 贪心 |
| `top_p` | 0.9 | |
| `top_k` | 0 | 0 = 不限制 |
| `repetition_penalty` | 1.1 | 1.0 = 不惩罚 |
| `max_tokens` | 256 | 上限 8192，且受 `--max-seq` 约束 |
| `seed` | 0 | 0 = 用时间派生；非 0 可复现 |
| `stop` | 见下 | 字符串或字符串数组 |
| `stream` | false | true 时走 SSE |

### 默认停止词

纯文本对话模板下，模型会自然地续写下一轮对话。服务端默认把下面四个当停止词：

```
\nuser:   \nassistant:   \nUser:   \nAssistant:
```

需要完整长回复时请显式传 `stop: []`（空数组不会覆盖默认值 —— 想关掉就传一个不会出现的串）。

### 响应示例

非流式：

```json
{"id":"chatcmpl-...","object":"chat.completion","created":1795838042,
 "model":"pie",
 "choices":[{"index":0,"message":{"role":"assistant","content":"你好，很高兴为你服务"},
             "finish_reason":"stop"}],
 "usage":{"prompt_tokens":9,"completion_tokens":14,"total_tokens":23}}
```

流式（每行一个 `data:`，以 `data: [DONE]` 结束）：

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"你好"},"finish_reason":null}]}

data: {"id":"chatcmpl-...",...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

### `/v1/pie/stats`

```json
{"prompt_tokens":9,"completion_tokens":14,"seconds":42.6,
 "tokens_per_second":0.33,"seconds_per_token":3.04,
 "finish_reason":"stop","forwards":22,"engine_seconds":42.35,
 "max_seq":512,"vocab_size":129280,"model":"pie-40"}
```

`forwards` / `engine_seconds` 是**引擎累计值**（跨请求），WebUI 用它算累计吞吐。

## 环境变量

沿用引擎那一套（服务端只是把它们填进 `ModelParams`）：

| 变量 | 作用 |
|---|---|
| **`DSV41_GPUS`** | 用哪些卡，如 `0,1`。**不设就是纯 CPU，慢上百倍** |
| `DSV41_RESIDENT_MB` | 常驻池大小 |
| `DSV41_ZONE_M` | 分区槽数（0 = 纯 LRU） |
| `DSV41_ENGRAM_RESERVE_GIB` | Engram 表**不能**占用的内存（GiB） |
| `DSV41_ENGRAM_SCALE` | Engram 注入强度（浮点，不设用默认） |
| `DSV41_ENGRAM_STATS` | 设了就打印 Engram 命中统计 |
| `DSV41_TEMP` | 采样温度（服务端已被请求参数覆盖） |

> 注意变量名是 **`DSV41_GPUS`（复数）**。写成 `DSV41_GPU` 不会报错，但会被静默忽略 ——
> 表现就是日志里出现 `[WARN] DSV41_GPUS 未设置` 和 `[SH-SLOW] ... ptr=0/0/0`。

## WebUI

`webui/` 三个文件，零依赖（无 npm、无 CDN）：

- `index.html` — 布局
- `style.css` — 深色主题
- `app.js` — 用 `fetch` + `ReadableStream` 解析 SSE

功能：

- 流式输出（可关）
- 采样参数滑杆（temperature / top_p / top_k / 重复惩罚 / max_tokens / seed）
- 系统提示
- 停止词
- 每条回复下方显示 token 数与 tok/s
- 侧栏显示 `vocab` / `max_seq` / 上次 tok/s / 累计 s/token
- 「停止」按钮（中断生成）

构建时 CMake 会把 `webui/` 复制到 exe 旁边；也可以 `--webui` 指定别处。

## 已知限制

1. **单请求串行**：引擎是单实例，并发请求会排队（本机单人使用足够）
2. **对话模板是纯文本** `role: content\n...assistant: `：这个引擎面向量化权重，
   词表里不一定有 `<|im_start|>` 之类特殊 token，硬用反而更差
3. **多轮上下文**由 WebUI 自己维护并整体重发（服务端不保存会话状态）
4. 每个请求都从 `pos=0` 重新 prefill（KV 不复用）—— 多轮对话越长越慢。
   要提速需要做 prefix cache，属于后续工作

## 实测（GSQ-RCO IQ2_XS + Engram，双卡，max_seq=512）

```
[INFO] 使用 GPU: 0 1
[BW] dev=0 5.543 GB/s   dev=1 2.963 GB/s

非流式 24 token：44.8 s（含 13 token prefill）
  → 1.22 s/forward
质量：
  "用一句话介绍你自己" → "我是一个 AI 助手，专注于提供准确信息和协助解决问题。"
  "中国的首都是哪里？"  → "中国的首都是北京。"
流式：逐字到达，中文切分正确（UTF-8 不完整序列会被缓冲，不会输出半个汉字）
```
