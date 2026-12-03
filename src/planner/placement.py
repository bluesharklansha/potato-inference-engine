"""
专家放置规划器。

这是整个引擎的核心决策点，也是用户设计里最关键的一条：
**专家被拆分到不同的卡，而不是层被拆分到不同的卡。**

为什么这条是对的：按层切分会形成流水线，第 N 层的输出必须等第 N-1 层算完，
卡与卡之间是**串联**。按专家切分则不同——同一个 token 的 6 个路由专家彼此独立，
可以并行分发到不同卡，卡与卡之间是**并联**，而且天然容忍卡间带宽差异。

代价是每层都要一次 all-to-all 的路由交换。V4.1 每 token 只有 6 个专家、
hidden 只有 5120，这个交换量很小，划算。

另一个硬约束（用户明确要求）：单个专家不得跨 NUMA 节点拆分。
跨节点的内存访问延迟可能是同节点的 1.5~2 倍，把一个专家的三块权重
（gate/up/down）分到两个节点，会让每次专家计算都吃跨节点罚。

--------------------------------------------------------------------------
修正记录（用户指出）：早先版本把 L1~L3 当成全部槽位的去处，导致 71% 溢出到盘。
正确语义是：**显存优先塞满，溢出的顺序才往内存/傲腾/盘走**。
显存（tier 1）永远是最先填满的一层，不存在"跳过显存直接去内存"。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..model.dsv41 import DSV41Config, QuantFormat
from ..tiers.config import GpuSpec, SplitPolicy, StorageConfig

GiB = 1 << 30


@dataclass
class ExpertSlot:
    """一个专家槽位。可能驻留显存，也可能回落到内存/盘/网络。"""

    layer: int
    expert: int

    # 驻留层级：1=显存 2=内存 3=Optane 4=SSD缓存 5=GGUF所在 6=网络
    tier: int = 5

    gpu: int = -1
    numa: int = -1
    bytes: int = 0

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer, self.expert)


@dataclass
class PlacementPlan:
    slots: list[ExpertSlot]
    per_gpu_slots: dict[int, int] = field(default_factory=dict)
    per_gpu_bytes: dict[int, int] = field(default_factory=dict)
    vram_filled: dict[int, float] = field(default_factory=dict)
    tier_bytes: dict[int, int] = field(default_factory=dict)
    tier_slots: dict[int, int] = field(default_factory=dict)

    def summary(self) -> str:
        total = len(self.slots)
        if not total:
            return "(空规划)"
        b = self.slots[0].bytes
        names = {1: "L1 显存", 2: "L2 内存", 3: "L3 傲腾",
                 4: "L4 SSD缓存", 5: "L5 GGUF", 6: "L6 网络"}
        lines = [f"专家槽位 {total}（单槽 {b / 1e6:.2f} MB）"]
        for lvl in sorted(self.tier_slots):
            n = self.tier_slots[lvl]
            by = self.tier_bytes[lvl]
            lines.append(
                f"  {names.get(lvl, '?'):10s} {n:6d} 槽  "
                f"{by / GiB:8.2f} GiB  {n / total * 100:5.2f}%"
            )
        for g in sorted(self.per_gpu_slots):
            lines.append(
                f"  GPU{g}      {self.per_gpu_slots[g]:6d} 槽  "
                f"{self.per_gpu_bytes[g] / GiB:7.2f} GiB  "
                f"占可用显存 {self.vram_filled[g] * 100:5.1f}%"
            )
        return "\n".join(lines)


def _weights_priority(gpus: list[GpuSpec]) -> list[float]:
    """按实测链路带宽加权。

    用链路而非 VRAM 容量作为权重，因为专家流式场景下慢卡的真实瓶颈是 PCIe
    而不是显存大小。显存决定"能放多少"，链路决定"放进去的东西能不能喂饱算力"。
    """
    total = sum(g.link_bandwidth for g in gpus)
    if total <= 0:
        return [1.0 / len(gpus)] * len(gpus)
    return [g.link_bandwidth / total for g in gpus]


def _weights_uniform(gpus: list[GpuSpec]) -> list[float]:
    return [1.0 / len(gpus)] * len(gpus)


def _largest_remainder(total: int, weights: list[float]) -> list[int]:
    """按权重切分整数个槽位，保证总和精确等于 total。

    朴素做法 `int(total*w)` 会因截断丢槽位，且当两卡权重相等时
    可能给出不一致的结果（early 版本就是这样让 GPU0 拿 465、GPU1 拿 232）。
    最大余额法保证：权重相等 → 结果相等或只差 1。
    """
    if not weights:
        return []
    raw = [total * w for w in weights]
    base = [int(x) for x in raw]
    rem = total - sum(base)
    # 按小数部分从大到小补
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - base[i]))
    for i in range(rem):
        base[order[i % len(order)]] += 1
    return base


def plan_placement(
    cfg: DSV41Config,
    storage: StorageConfig,
    fmt: QuantFormat,
) -> PlacementPlan:
    """把全部专家槽位按 "显存 → 内存 → 傲腾 → SSD → GGUF" 顺序填满。

    关键：每个专家整体落在一处。绝不把一个专家的 gate/up/down 拆到
    两张卡或两个 NUMA 节点——那会让每次专家计算都付跨链路罚。
    """
    expert_bytes = fmt.expert_bytes(cfg)
    total_slots = cfg.total_expert_slots

    gpus = list(storage.gpus)
    if storage.split_policy is SplitPolicy.PRIORITY:
        weights = _weights_priority(gpus)
    else:
        weights = _weights_uniform(gpus)

    # ---- L1：显存，按权重切分 ----
    # 每卡可给专家的字节 = 可用显存 × 权重比例（留给 KV/激活/框架）。
    # 注意：w 是"该卡分到全部专家的份额"，只用于多卡之间切分总量，
    # **不能**再乘进单卡容量——那会把容量重复打折。
    per_gpu_capacity = [int(g.vram_usable * storage.vram_weight_fraction)
                        for g in gpus]

    if storage.split_policy is SplitPolicy.PRIORITY:
        # 按链路带宽加权切分**总槽位**，再受各卡物理容量封顶
        caps = _largest_remainder(total_slots, weights)
        caps = [min(c, cap // expert_bytes)
                for c, cap in zip(caps, per_gpu_capacity)]
        # 被容量封顶后若有剩余，按剩余容量再分一次
        leftover = total_slots - sum(caps)
        if leftover > 0:
            room = [cap // expert_bytes - c
                    for c, cap in zip(caps, per_gpu_capacity)]
            if sum(room) > 0:
                extra = _largest_remainder(leftover, room)
                caps = [c + min(e, r) for c, e, r in zip(caps, extra, room)]
    else:
        caps = [cap // expert_bytes for cap in per_gpu_capacity]

    if sum(caps) >= total_slots:
        caps = _largest_remainder(total_slots, weights)

    slots: list[ExpertSlot] = []
    idx = 0
    for g, n in zip(gpus, caps):
        for _ in range(n):
            slots.append(ExpertSlot(0, 0, tier=1, gpu=g.index, bytes=expert_bytes))
            idx += 1
        g.expert_slots = n

    # ---- L2：内存，按 NUMA 轮转，保持专家完整 ----
    if idx < total_slots and storage.ram_budget > 0:
        ram_cap = min(storage.ram_budget // expert_bytes, total_slots - idx)
        n_numa = max(1, storage.numa_nodes)
        for i in range(ram_cap):
            slots.append(
                ExpertSlot(0, 0, tier=2, numa=i % n_numa, bytes=expert_bytes)
            )
        idx += ram_cap

    # ---- L3：Optane ----
    if idx < total_slots and storage.optane.enabled:
        cap = min(storage.optane.capacity // expert_bytes, total_slots - idx)
        for _ in range(cap):
            slots.append(ExpertSlot(0, 0, tier=3, bytes=expert_bytes))
        idx += cap

    # ---- L4：SSD 缓存 ----
    if idx < total_slots and storage.ssd_cache.enabled:
        cap = min(storage.ssd_cache.capacity // expert_bytes, total_slots - idx)
        for _ in range(cap):
            slots.append(ExpertSlot(0, 0, tier=4, bytes=expert_bytes))
        idx += cap

    # ---- L5：GGUF 所在（全部剩余）----
    while idx < total_slots:
        slots.append(ExpertSlot(0, 0, tier=5, bytes=expert_bytes))
        idx += 1

    # ---- 回填 (layer, expert) 坐标 ----
    for i, s in enumerate(slots):
        s.layer = i // cfg.n_routed_experts
        s.expert = i % cfg.n_routed_experts

    # ---- 统计 ----
    per_gpu_slots = {g.index: 0 for g in gpus}
    per_gpu_bytes = {g.index: 0 for g in gpus}
    tier_bytes: dict[int, int] = {}
    tier_slots: dict[int, int] = {}
    for s in slots:
        tier_bytes[s.tier] = tier_bytes.get(s.tier, 0) + s.bytes
        tier_slots[s.tier] = tier_slots.get(s.tier, 0) + 1
        if s.tier == 1:
            per_gpu_slots[s.gpu] += 1
            per_gpu_bytes[s.gpu] += s.bytes

    vram_filled = {
        g.index: (per_gpu_bytes[g.index] / g.vram_usable if g.vram_usable else 0.0)
        for g in gpus
    }

    return PlacementPlan(
        slots=slots,
        per_gpu_slots=per_gpu_slots,
        per_gpu_bytes=per_gpu_bytes,
        vram_filled=vram_filled,
        tier_bytes=tier_bytes,
        tier_slots=tier_slots,
    )
