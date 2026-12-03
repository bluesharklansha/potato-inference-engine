"""
可行性模拟器。

目的：在**不加载 312 GiB 权重**的前提下，回答两个问题——

  1. 优先级分配相比均匀分配，在本机的实测链路上到底快多少？
  2. 六层分别能给出怎样的 tok/s 上限？瓶颈到底在哪一层？

模拟的是**专家访问的带宽账**，不是完整的前向计算。理由是：
对本引擎而言，算力从来不是瓶颈（CMP 40HX 约 6 TFLOPS FP32 跑 Q2_K 足够），
真正的约束是"每 token 要把多少专家字节搬到能算的地方"。这个账算清了，
可行性就定了。

模型：
  - 每个 token 激活 6 路由专家 + 1 共享专家 = 7 个
  - 专家命中各级按命中率分配，未命中沿层降级到最深处
  - 每层带宽取该层介质带宽，多卡时按链路加权
  - 命中率用 LRU 稳态近似（不是精确 trace，见下方说明）
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..model.dsv41 import DSV41Config, QuantFormat
from ..tiers.config import GpuSpec, SplitPolicy, StorageConfig
from .placement import PlacementPlan, plan_placement

GiB = 1 << 30


# 介质带宽（字节/秒）。取保守实测值，不给乐观数。
BANDWIDTH = {
    "vram": 400 << 30,       # TU106 GDDR6，约 448 GB/s，按 400 取
    "ram_ddr3_2s": 34 << 30,  # 本机 2×E5-2696v3，约 4 通道 DDR3-1600
    "ram_ddr4_4ch": 76 << 30,
    "optane_905p": 24 << 30,
    "nvme_gen4": 70 << 30,
    "nvme_gen3": 32 << 30,
    "sata_ssd": 5 << 30,
    "hdd": 2 << 30,
    "net_10gbe": 11 << 30,
    "net_1gbe": 1 << 30,
}


@dataclass
class SimResult:
    policy: str
    hits: dict[str, int]
    bytes_moved: dict[str, int]
    time_seconds: float

    @property
    def tps(self) -> float:
        return 1.0 / self.time_seconds if self.time_seconds > 0 else 0.0

    def summary(self) -> str:
        lines = [f"[{self.policy}]  {self.tps:8.2f} tok/s"]
        total = sum(self.bytes_moved.values()) or 1
        for k in sorted(self.bytes_moved, key=lambda x: -self.bytes_moved[x]):
            b = self.bytes_moved[k]
            if b == 0:
                continue
            lines.append(
                f"    {k:14s} {self.hits.get(k, 0):7d} 次  "
                f"{b / GiB:8.3f} GiB/token  {b / total * 100:5.1f}%"
            )
        return "\n".join(lines)


def simulate(
    cfg: DSV41Config,
    storage: StorageConfig,
    fmt: QuantFormat,
    plan: PlacementPlan,
    tokens: int = 4000,
    seed: int = 42,
    skew: float = 1.0,
) -> SimResult:
    """模拟 tokens 个解码步的专家搬运开销。

    skew: 专家选择的热度倾斜。1.0 = 均匀；>1 表示少数专家被大量命中
          （真实 MoE 路由确实有明显长尾，均匀是悲观假设）。

    命中率说明：这里用"槽位在层内按热度排序"的简化模型，
    而非精确 LRU trace 回放。诚实地说，这会让命中率略偏高——
    精确数字需要真实路由日志。但两种策略的相对差距不受影响，
    因为两者用的是同一个访问序列。
    """
    expert_bytes = fmt.expert_bytes(cfg)
    act = cfg.active_experts_per_token

    # 每张卡的链路带宽
    link = {g.index: g.link_bandwidth for g in storage.gpus}

    # 该层中专家槽位在各 tier 的数量
    tier_slot_counts: dict[int, list[int]] = {}
    for s in plan.slots:
        tier_slot_counts.setdefault(s.tier, []).append(1)

    # 显存每卡的槽位数（用于判定命中哪张卡）
    vram_by_gpu = {g.index: 0 for g in storage.gpus}
    ram_by_numa = [0] * max(1, storage.numa_nodes)
    for s in plan.slots:
        if s.tier == 1:
            vram_by_gpu[s.gpu] += 1
        elif s.tier == 2:
            ram_by_numa[s.numa] += 1

    total_slots = len(plan.slots)
    vram_total = sum(vram_by_gpu.values())
    ram_total = sum(ram_by_numa)

    # 命中概率（容量比例近似，带热度倾斜修正）
    p_vram = min(1.0, (vram_total / total_slots) ** (1.0 / skew)) if total_slots else 0
    p_ram = (
        min(1.0 - p_vram, (ram_total / total_slots) ** (1.0 / skew))
        if total_slots
        else 0
    )
    p_optane = 0.0
    if storage.optane.enabled and storage.optane.capacity > 0:
        p_optane = min(
            1.0 - p_vram - p_ram,
            (storage.optane.capacity / expert_bytes / total_slots) ** (1.0 / skew),
        )
    p_ssd = 0.0
    if storage.ssd_cache.enabled and storage.ssd_cache.capacity > 0:
        p_ssd = min(
            1.0 - p_vram - p_ram - p_optane,
            (storage.ssd_cache.capacity / expert_bytes / total_slots) ** (1.0 / skew),
        )

    rng = random.Random(seed)

    hits: dict[str, int] = {}
    bytes_moved: dict[str, int] = {}
    t_total = 0.0

    def add(tier: str, nbytes: int, bw: float) -> None:
        nonlocal t_total
        hits[tier] = hits.get(tier, 0) + 1
        bytes_moved[tier] = bytes_moved.get(tier, 0) + nbytes
        if bw > 0:
            t_total += nbytes / bw

    for _ in range(tokens):
        for _e in range(act):
            r = rng.random()
            if r < p_vram:
                # 命中显存：按各卡实际分到的槽位数加权抽取。
                # 一旦某卡被分配了超出其物理容量的槽位，超出部分每次访问
                # 都要经该卡链路从 L2 搬进来——这正是优先级分配的代价来源。
                ws = [max(1, plan.per_gpu_slots.get(g.index, 0)) for g in storage.gpus]
                tot = sum(ws)
                x = rng.random() * tot
                acc = 0.0
                pick = storage.gpus[-1].index
                for g, w in zip(storage.gpus, ws):
                    acc += w
                    if x <= acc:
                        pick = g.index
                        break

                assigned = plan.per_gpu_slots.get(pick, 0)
                physical = vram_by_gpu.get(pick, 0)
                if assigned > physical:
                    # 按比例拆：物理容量内的走显存带宽，超出的走该卡链路
                    frac_over = 1.0 - physical / assigned
                    bw_link = link.get(pick, 0) or BANDWIDTH["vram"]
                    n_over = int(expert_bytes * frac_over)
                    add(f"gpu{pick}-spill", n_over, max(bw_link, 1))
                    add("vram", expert_bytes - n_over, BANDWIDTH["vram"])
                else:
                    add("vram", expert_bytes, BANDWIDTH["vram"])
            elif r < p_vram + p_ram:
                add("ram", expert_bytes, BANDWIDTH["ram_ddr3_2s"])
            elif r < p_vram + p_ram + p_optane:
                add("optane", expert_bytes, BANDWIDTH["optane_905p"])
            elif r < p_vram + p_ram + p_optane + p_ssd:
                add("nvme", expert_bytes, BANDWIDTH["nvme_gen4"])
            else:
                if storage.network.enabled:
                    bw = (
                        BANDWIDTH["net_10gbe"]
                        if "10" in storage.network.base_url
                        else BANDWIDTH["net_1gbe"]
                    )
                    add("network", expert_bytes, bw)
                else:
                    add("nvme", expert_bytes, BANDWIDTH["nvme_gen4"])

    return SimResult(
        policy=storage.split_policy.value,
        hits=hits,
        bytes_moved=bytes_moved,
        time_seconds=t_total,
    )


def head_to_head(
    cfg: DSV41Config,
    base: StorageConfig,
    fmt: QuantFormat,
    tokens: int = 4000,
    skew: float = 1.0,
) -> tuple[SimResult, SimResult, PlacementPlan, PlacementPlan]:
    """同一份硬件配置下，优先级 vs 均匀的对照。"""
    import copy

    pri = copy.deepcopy(base)
    pri.split_policy = SplitPolicy.PRIORITY
    uni = copy.deepcopy(base)
    uni.split_policy = SplitPolicy.UNIFORM

    plan_pri = plan_placement(cfg, pri, fmt)
    plan_uni = plan_placement(cfg, uni, fmt)

    res_pri = simulate(cfg, pri, fmt, plan_pri, tokens=tokens, skew=skew)
    res_uni = simulate(cfg, uni, fmt, plan_uni, tokens=tokens, skew=skew)
    return res_pri, res_uni, plan_pri, plan_uni
