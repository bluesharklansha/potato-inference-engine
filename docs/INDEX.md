# 文档索引

**判据：这里列出的才是当前有效文档。`docs/archive/` 下的都是历史快照，不代表现状。**

## 当前有效

| 文档 | 讲什么 |
|---|---|
| `BUILD.md` | 构建步骤、开关、测试怎么跑 |
| `COMPATIBILITY.md` | 设备/驱动/CUDA 版本的实际情况与限制 |
| `SERVER.md` | OpenAI 兼容服务端怎么起、接口与环境变量 |
| `ARCHITECTURE.md` | 分层与数据流 |
| `MODULES.md` / `NEW_MODULES.md` | 模块职责 |
| `SCHEDULER.md` | 专家调度（GPU lane / CPU lane / 动态认领） |
| `LOADER.md` | GGUF 加载与分片 |
| `UD_LAYOUT.md` | 分片与张量布局 |
| `REQUIREMENTS.md` | 需求与约束 |
| `TESTING-CONVENTION.md` | 测试约定 |

## 归档（历史，别当现状）

`docs/archive/` —— 交接记录、每日进度、旧机器环境、旧基线。
见 `docs/archive/README.md`，那里列了「旧文档说错、实际是什么」的对照表。

## 文档纪律（踩过坑，写下来）

1. **不写没实测过的数字**。测试通过数、速度、驱动版本这类一定要写测法。
2. **环境变量必须先在代码里 grep 到**再写进文档。写了两轮不存在的变量
   （`DSV41_LANE_SPLIT`、`DSV41_ENGRAM_CACHE_GIB`），害得参数扫描测的是噪声。
3. **速度必须写口径**：本轮起统一用稳态口径（最后一个 `[STAGE] pos=N 总计 X ms`），
   不用「整轮平均每 token」—— 后者会把冷启 token 算进去，凭空多出 ±30% 误差。
4. **测速前先确认空载**（无残留 `dsv41_*` 进程、GPU util ≤ 10%）。
   残留 2~3 个各占 11 GB 的进程会把 144 GiB 模型的页冲掉，`experts` 从 500 涨到 1800。
