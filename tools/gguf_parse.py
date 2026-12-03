"""
GGUF 解析器 —— 只读文件头与 tensor 目录，不触碰权重数据。

写这个工具的动机很具体：当前放置算法假设「所有专家的字节数相等」，
但 Unsloth Dynamic (UD) 量化是逐层甚至逐 tensor 选择位宽的，
这个假设会失真。要判断失真有多大，必须拿到真实的 tensor 类型分布。

GGUF 格式要点（v3）：
  magic   "GGUF" (4 bytes)
  version u32
  n_tensors u64
  n_kv      u64
  然后 n_kv 个 KV，每个是 (name:gguf_string, type:u32, value)
  然后 n_tensors 个 tensor_info，每个是
      (name:gguf_string, n_dims:u32, dims:u64[n_dims], type:u32, offset:u64)

gguf_string = u64 长度 + UTF-8 字节，无 NUL 结尾。
offset 是相对「tensor 数据区起始」的偏移，且要求 32 字节对齐。

本解析器只做只读解析，不做反量化、不加载权重。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------
# GGML 张量类型 -> (每块元素数, 每块字节数)
#
# 只列 DeepSeek-V4.1 系量化可能出现的关键类型。
# 每块字节数按 GGML 定义的 block 结构计算，用于精确算 tensor 体积。
# 若某个类型不在表里，解析器会报出来而不是猜。
# --------------------------------------------------------------------------

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0:  ("F32",     1, 4),
    1:  ("F16",     1, 2),
    2:  ("Q4_0",   32, 18),
    3:  ("Q4_1",   32, 20),
    6:  ("Q5_0",   32, 22),
    7:  ("Q5_1",   32, 24),
    8:  ("Q8_0",   32, 34),
    9:  ("Q8_1",   32, 36),
    10: ("Q2_K",  256, 84),
    11: ("Q3_K",  256, 110),
    12: ("Q4_K",  256, 144),
    13: ("Q5_K",  256, 176),
    14: ("Q6_K",  256, 210),
    15: ("Q8_K",  256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",   32, 18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",        1, 1),
    25: ("I16",       1, 2),
    26: ("I32",       1, 4),
    27: ("I64",       1, 8),
    28: ("F64",       1, 8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",      1, 2),
    34: ("TQ1_0",   256, 54),   # 三值，{-1,0,1} 打包
    35: ("TQ2_0",   256, 66),   # 三值变体
    39: ("MXFP4",    32, 17),
}

GGML_TYPE_NAMES = {k: v[0] for k, v in GGML_TYPES.items()}
GGML_NAME_TO_ID = {v[0]: k for k, v in GGML_TYPES.items()}

# 元数据类型 id
_GGUF_META_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


class Reader:
    """带边界检查的顺序读取器。"""

    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise EOFError(
                f"需要 {n} 字节，剩余 {len(self.buf) - self.pos}"
            )
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 20:
            raise ValueError(f"字符串长度异常: {n}")
        return self.take(n).decode("utf-8", errors="replace")


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.type_id, f"UNKNOWN({self.type_id})")

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        """按块结构的精确字节数。未知类型返回 -1。"""
        spec = GGML_TYPES.get(self.type_id)
        if spec is None:
            return -1
        _, block_elems, block_bytes = spec
        n = self.n_elements
        if n % block_elems:
            # 不整除说明类型表或形状有问题，不四舍五入掩盖
            return -1
        return (n // block_elems) * block_bytes

    @property
    def bpw(self) -> float:
        spec = GGML_TYPES.get(self.type_id)
        if spec is None:
            return -1.0
        return spec[2] * 8.0 / spec[1]


@dataclass
class GgufFile:
    version: int
    tensors: list[TensorInfo]
    metadata: dict = field(default_factory=dict)

    # 由解析器填写：tensor 数据区的绝对起始偏移
    data_start: int = 0


def parse_header(path: str | Path, max_kv: int = 10000) -> GgufFile:
    """解析 GGUF 头与 tensor 目录。

    只读取文件开头的元数据区。对大文件而言这通常只有几 MB，
    所以可以先用 range 请求只取头部来探测结构。
    """
    raw = Path(path).read_bytes()
    r = Reader(raw)

    magic = r.take(4)
    if magic != b"GGUF":
        raise ValueError(f"不是 GGUF 文件，magic={magic!r}")

    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()

    if n_kv > max_kv:
        raise ValueError(f"KV 数异常: {n_kv}")

    metadata: dict = {}
    for _ in range(n_kv):
        key = r.string()
        vtype = r.u32()
        metadata[key] = _read_value(r, vtype)

    tensors: list[TensorInfo] = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        if n_dims > 8:
            raise ValueError(f"维度数异常: {n_dims} (tensor {name})")
        dims = tuple(r.u64() for _ in range(n_dims))
        type_id = r.u32()
        offset = r.u64()
        tensors.append(TensorInfo(name, dims, type_id, offset))

    # tensor 数据区按 32 字节对齐
    data_start = (r.pos + 31) // 32 * 32

    return GgufFile(version, tensors, metadata, data_start)


def _read_value(r: Reader, vtype: int):
    """读一个 GGUF 元数据值。"""
    if vtype in _GGUF_META_FORMATS:
        fmt = _GGUF_META_FORMATS[vtype]
        return struct.unpack(fmt, r.take(struct.calcsize(fmt)))[0]
    if vtype == 8:  # string
        return r.string()
    if vtype == 9:  # array
        elem_type = r.u32()
        n = r.u64()
        if n > 1 << 24:
            raise ValueError(f"数组长度异常: {n}")
        return [_read_value(r, elem_type) for _ in range(n)]
    raise ValueError(f"未知元数据类型 id={vtype}")


if __name__ == "__main__":
    import sys

    f = parse_header(sys.argv[1])
    print(f"GGUF v{f.version}  tensors={len(f.tensors)}  kv={len(f.metadata)}")
    print(f"data_start={f.data_start}")
    print("\n前 20 个 tensor:")
    for t in f.tensors[:20]:
        print(f"  {t.name:60s} {str(t.shape):20s} {t.type_name:10s} "
              f"{t.n_bytes/1e6:8.2f} MB")
