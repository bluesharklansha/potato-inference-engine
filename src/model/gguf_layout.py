"""
从真实 GGUF 元数据推导的 V4.1 Flash 布局。

与 `dsv41.py` 的区别：那份是手抄 config.json 的近似常量；
这份是**解析真实 GGUF 后得到的精确布局**，包括：
  - 每层专家张量的真实形状与类型
  - 单个专家的精确字节数（按块结构算，不是估）
  - engram 表的真实形状与行大小
  - 各 tensor 落在哪个 split 分片

数据来源（2026-10-23 实测）：
  unsloth/DeepSeek-V4.1-Flash-1017-GGUF / UD-IQ1_S
  part1  -> 纯元数据，5,780,923 B，96 个 KV，0 个 tensor
  part2  -> 464 个 tensor，split.no=1
  part5  -> 1 个 tensor，split.no=4，即 engram 表

关键发现：
  blk.N.ffn_{gate,up,down}_exps.weight 形状为 (5120,2304,384) 等，
     最后一维 384 = 专家数，专家在物理上连续，
     单专家字节 = 层字节 / 384 = 2654.21 MB / 384 = 6.91 MB
  所有 17 个含专家的层**完全一致**（uniform=True），
     所以「变长槽位」这个担心不成立。
  per_layer_token_embd.weight 形状 (256, 768022850) IQ4_NL，
     768022850 = 384006168 + 384016682，正好是两个 engram 表的拼接。
"""

from __future__ import annotations

from dataclasses import dataclass


# --------------------------------------------------------------------------
# 从 GGUF 实测的常量
# --------------------------------------------------------------------------

# 专家张量：形状 -> 每层每专家的字节数
# 由 (5120,2304,384) @ IQ1_S 推得：2654.21 MB / 384
EXPERT_BYTES_PER_LAYER_IQ1S = 6_911_000   # 约值，精确值见下方函数

# 每层三个专家张量的精确字节（两处形状不同，但字节数相同）
_TENSOR_GATE_UP_ELEMS = 5120 * 2304 * 384
_TENSOR_DOWN_ELEMS = 2304 * 5120 * 384

# IQ1_S: 每块 256 元素 / 50 字节
_IQ1S_BLOCK_ELEMS = 256
_IQ1S_BLOCK_BYTES = 50

_IQ4NL_BLOCK_ELEMS = 32
_IQ4NL_BLOCK_BYTES = 18


def expert_bytes_per_layer(bpw_kind: str = "IQ1_S") -> int:
    """单层单个专家的字节数。

    IQ1_S 下：每层三个张量各 884.74 MB，合计 2654.21 MB，
    除以 384 个专家 = 6.91 MB。
    """
    if bpw_kind == "IQ1_S":
        per_tensor = (_TENSOR_GATE_UP_ELEMS // _IQ1S_BLOCK_ELEMS) * _IQ1S_BLOCK_BYTES
        return (per_tensor * 3) // 384
    raise KeyError(f"未测量的格式: {bpw_kind}（先解析 GGUF 再添加）")


@dataclass(frozen=True)
class EngramLayout:
    """engram（PLE）表的真实布局。

    这是**查表**，不是矩阵乘。访问模式是按行随机取值，
    所以它必须走独立的缓存路径，不能混进专家调度。
    """

    tensor_name: str = "per_layer_token_embd.weight"
    n_rows: int = 768_022_850          # 两个表拼起来
    head_dim: int = 256
    type_name: str = "IQ4_NL"
    split_index: int = 4               # 在 part5

    # 两个子表的行数，用于按表定位
    table_rows: tuple[int, int] = (384_006_168, 384_016_682)

    @property
    def row_bytes(self) -> int:
        """单行字节数。IQ4_NL: 每 32 元素 18 字节。"""
        return (self.head_dim // _IQ4NL_BLOCK_ELEMS) * _IQ4NL_BLOCK_BYTES

    @property
    def total_bytes(self) -> int:
        return self.n_rows * self.row_bytes

    def row_offset(self, table: int, row: int) -> int:
        """定位某张表的某一行在 tensor 内的字节偏移。

        table=0 是第一张表，table=1 是第二张。
        两张表在同一个 tensor 里首尾相接。
        """
        if table not in (0, 1):
            raise ValueError("table 必须是 0 或 1")
        base_row = 0 if table == 0 else self.table_rows[0]
        if not (0 <= row < self.table_rows[table]):
            raise ValueError(f"row {row} 越界（表 {table} 有 "
                             f"{self.table_rows[table]} 行）")
        return (base_row + row) * self.row_bytes


ENGRAM = EngramLayout()


# --------------------------------------------------------------------------
# 分片 -> 内容映射（由 split.no 实测）
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitInfo:
    index: int          # 1-based，对应文件名 0000N-of-0000M
    split_no: int       # GGUF 里的 split.no（0-based）
    content: str        # 内容说明
    size_bytes: int


UD_IQ1_S_SPLITS: tuple[SplitInfo, ...] = (
    SplitInfo(1, 0, "元数据头（96 KV，0 tensor）", 5_780_923),
    SplitInfo(2, 1, "tensor 主体（464 个，含 blk.0-16 专家）", 49_120_285_248),
    SplitInfo(3, 2, "tensor 主体（续）", 48_899_707_008),
    SplitInfo(4, 3, "tensor 主体（尾）", 24_358_544_704),
    SplitInfo(5, 4, "engram 表 per_layer_token_embd（103 GiB）", 110_595_290_592),
)

UD_IQ1_S_TOTAL = sum(s.size_bytes for s in UD_IQ1_S_SPLITS)


def report() -> str:
    """打印从真实元数据推导的布局摘要。"""
    eb = expert_bytes_per_layer()
    lines = [
        f"UD-IQ1_S 总计 {UD_IQ1_S_TOTAL / 2**30:.2f} GiB，{len(UD_IQ1_S_SPLITS)} 片",
        "",
        "分片内容：",
    ]
    for s in UD_IQ1_S_SPLITS:
        lines.append(
            f"  part{s.index}  split.no={s.split_no}  "
            f"{s.size_bytes / 2**30:7.2f} GiB  {s.content}"
        )

    lines += [
        "",
        f"专家布局：单专家单层 {eb / 1e6:.2f} MB",
        f"  每层 3 个张量 × 884.74 MB = 2654.21 MB，÷384 专家",
        f"  40 层 × 384 专家 = 15360 槽，各层字节完全一致",
        "",
        "engram 布局：",
        f"  tensor {ENGRAM.tensor_name}",
        f"  形状 ({ENGRAM.head_dim}, {ENGRAM.n_rows})  {ENGRAM.type_name}",
        f"  行数 {ENGRAM.n_rows} = {ENGRAM.table_rows[0]} + {ENGRAM.table_rows[1]}",
        f"  单行 {ENGRAM.row_bytes} B，总计 {ENGRAM.total_bytes / 2**30:.2f} GiB",
        "  性质：按行随机查表，非矩阵乘，必须走独立缓存路径",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
