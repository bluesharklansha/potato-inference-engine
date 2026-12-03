# 归档：历史记录，**不代表当前状态**

这些文件是开发过程中的快照（交接记录、进度、当日报告、旧机器环境、旧基线）。
保留是为了留痕，**不要当作现状来读**。

## 为什么单独归档

在还没归档之前，它们被反复当成当前事实引用，已经造成过这些误判：

| 旧文档里写的 | 实际 |
|---|---|
| `=== 109 passed, 0 failed ===`（BUILD.md） | 测试数后来变了；以 `dsv41_test.exe` 的实际输出为准 |
| `DSV41_WITH_CUDA=OFF`（默认） | 实际是 `option(... ON)`，默认 **ON** |
| `src/cuda/*.cu` 尚未编写 | 10 个 `.cu` 全在且参与构建 |
| `DSV41_LANE_SPLIT=4:2` | **代码里不存在这个变量**，写了也不生效 |
| `DSV41_ENGRAM_CACHE_GIB` | **不存在**；真实开关是 `DSV41_ENGRAM_RESERVE_GIB` / `DSV41_ENGRAM_SCALE` |
| 驱动 `581.94`、CUDA 在 `C:\Program Files\...` | 本机现在是驱动 `621.14`、CUDA 在 `D:\CUDA\v13.3` |
| 「对照 `/tools/verify.py` 的结果」 | 仓库里**没有任何 Python**，该文件不存在 |

## 当前有效文档看哪里

见 `docs/INDEX.md`。
