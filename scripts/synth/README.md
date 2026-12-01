# pie-synth-gen —— 稀疏「全 0」GGUF 生成器

生成一个**逻辑大小与真实模型相同、物理只占几 MB** 的 GGUF 分片集合，用来测试引擎的
「加载 / 分配 / 前向 / 采样」链路是否通。**它不是可用模型**，权重全是 0。

## 它做什么

1. `gen_gguf_headers.py`
   解析真实 GGUF 的头部（magic / version / metadata KV / tensor info），算出
   `data_start = header_end 按 general.alignment 对齐`，把 `[0, data_start)` 原样写进新文件，
   再把文件长度扩到与源文件相同（数据区此时是零）。
2. `sparsify_gguf.py`
   对每个文件 `FSCTL_SET_SPARSE` + `FSCTL_SET_ZERO_DATA`，把 `[data_start, EOF)` 打成洞。
   读回来是 0，但不占物理空间。
3. `run_split_pipeline.sh`
   把 1→2→复核串起来（含 `--verify-only` 那次只读统计）。

## 前置条件

- **NTFS 卷**。`FSCTL_SET_SPARSE` / `FSCTL_SET_ZERO_DATA` 是 NTFS 语义；
  在 ReFS / FAT32 / 网络盘上会把逻辑大小真正写满（144 GiB 那种）。
- Python 3.8+（只用标准库 + ctypes）。
- **一份真实 GGUF 作模板**（与你要测的架构一致）。脚本不改它的内容，只读头部。
- 逻辑大小 ≈ 真实模型大小；物理占用 ≈ 各分片头部（几 MB）。

## 用法

```bash
python gen_gguf_headers.py --src-dir <REAL_GGUF_DIR> --out-dir <OUT_DIR>
python sparsify_gguf.py    --manifest <OUT_DIR>/manifest.json
python sparsify_gguf.py    --manifest <OUT_DIR>/manifest.json --verify-only
```

或直接（脚本内路径全部参数化，没有写死本机路径）：

```bash
SRC=/path/to/real-gguf OUT=/path/to/synth bash run_split_pipeline.sh
```

参考实测（4 分片、IQ2_XS 模板）：

```
logical   144.57 GiB
allocated 5.25 MiB      (0.0036%)
读 1 GiB  0 个非零字节，1010–1017 MiB/s
```

## manifest.json

`gen_gguf_headers.py` 会写一份，字段含义：

| 字段 | 含义 |
|---|---|
| `name` | 分片文件名（与原分片同名） |
| `data_start` | 头部长度（按 alignment 对齐后的偏移），洞从这里开始 |
| `logical_size` | 该分片的逻辑字节数（= 源文件大小） |
| `n_tensors` / `n_kv` / `alignment` | 从源 GGUF 读到的头部信息，便于核对 |
| `total_logical` | 所有分片逻辑大小合计 |

`manifest.sample.json` 是一份真实样例，可对照。

## 重要警告

1. **这不是可用模型。** 权重全 0 → logits 全 0 → `argmax` 恒为 token id 0，
   输出会一直重复同一个 token（本机实测是 `<beginofsentence>`）。**这是预期行为**，
   不要当 bug 报。
2. **数值正确性没有被验证**，因为模型退化。它只能验证：能加载、能分配、能跑完 N 个 token、
   不崩、不产生 NaN/Inf。
3. **engram 路径不会被覆盖。** 全 0 权重下 `engram_multipliers` 全为 0，hasher 会主动禁用
   engram（日志：`[ENGRAM] hasher 构建失败: multipliers 含非正值`）。
4. **不要把这个模型传上网**（144 GiB 逻辑），也没必要——任何人用这两个脚本都能在本地重建。

## 许可

AGPL-3.0-only（与主仓库一致）。
