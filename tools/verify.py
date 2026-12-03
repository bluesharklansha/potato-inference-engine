"""
可行性验证：在本机真实配置下跑出结论。

运行：python tools/verify.py --quant UD-IQ1_S
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.dsv41 import CFG, format_by_name
from src.net.bandwidth import probe_links, recommend_policy
from src.planner.placement import plan_placement
from src.planner.simulator import BANDWIDTH, head_to_head
from src.tiers.config import (
    KV_PRESETS,
    CacheTier,
    GpuSpec,
    MediaKind,
    NetworkTier,
    SplitPolicy,
    StorageConfig,
)

GiB = 1 << 30


def build_storage(links, ram_gib: float = 40, optane_gib: float = 0) -> StorageConfig:
    """用**探测到的**链路状态构造配置。

    早先版本这里手写带宽，与 probe 结果打架，导致日志说 Gen1 而规划按 Gen2 算。
    现在唯一数据源就是 nvidia-smi 的当前协商状态。
    """
    if links:
        gpus = [
            GpuSpec(
                index=l.index,
                name=l.name,
                vram_total=8 * GiB,
                vram_reserve=0,
                link_bandwidth=l.bandwidth_bytes,
                numa_node=i % 2,
            )
            for i, l in enumerate(links)
        ]
    else:
        # 无 nvidia-smi 时的兜底：按本机实测 Gen1 x8
        gpus = [
            GpuSpec(0, "CMP 40HX (兜底)", 8 * GiB, 0, int(0.25 * 8 * GiB), 0),
            GpuSpec(1, "CMP 40HX (兜底)", 8 * GiB, 0, int(0.25 * 8 * GiB), 1),
        ]

    optane = CacheTier(3, MediaKind.DISABLED)
    if optane_gib > 0:
        optane = CacheTier(
            3, MediaKind.OPTANE, "/mnt/optane",
            capacity=int(optane_gib * GiB), enabled=True,
        )

    return StorageConfig(
        gpus=gpus,
        split_policy=SplitPolicy.PRIORITY,
        numa_nodes=2,
        pin_expert_to_numa=True,
        ram_bytes=int(48 * GiB),
        ram_budget=int(ram_gib * GiB),
        optane=optane,
        ssd_cache=CacheTier(4, MediaKind.DISABLED),
        gguf_media=MediaKind.NVME,
        network=NetworkTier(enabled=False),
        kv_policy=KV_PRESETS["sliding"],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="UD-IQ1_S")
    ap.add_argument("--tokens", type=int, default=1000)
    ap.add_argument("--skew", type=float, default=1.0)
    ap.add_argument("--ram", type=float, default=40, help="L2 可用 GiB")
    ap.add_argument("--optane", type=float, default=0, help="L3 傲腾 GiB")
    ap.add_argument("--reserve", type=int, default=0, help="每卡保留显存 MiB")
    ap.add_argument(
        "--link", default=None,
        help="覆盖链路带宽，逗号分隔 GB/s，如 '8,2' 表示 GPU0=8、GPU1=2。"
             "用于验证不对称链路下优先级分配的收益。",
    )
    args = ap.parse_args()

    fmt = format_by_name(args.quant)

    print("=" * 76)
    print(f"DeepSeek-V4.1-Flash-1017  可行性验证  量化={fmt.name} "
          f"({fmt.bits_per_weight} bpw)")
    print("=" * 76)

    print("\n[模型]")
    print(f"  层数 {CFG.num_hidden_layers}   路由专家 {CFG.n_routed_experts}/层"
          f"   槽位总计 {CFG.total_expert_slots}")
    print(f"  每 token 激活 {CFG.num_experts_per_tok} 路由 + {CFG.n_shared_experts} 共享"
          f" = {CFG.active_experts_per_token} 个")
    print(f"  激活比 {CFG.activation_ratio * 100:.2f}%")
    print(f"  单专家 {fmt.expert_bytes(CFG) / 1e6:.2f} MB"
          f"   每 token 上限 {CFG.per_token_stream_bytes(fmt.bits_per_weight) / 1e6:.2f} MB")

    print("\n[链路] nvidia-smi 实测")
    links = probe_links()
    if links:
        for l in links:
            print("  " + l.describe())
        pol, why = recommend_policy(links)
        print(f"  推荐 {pol.value}：{why}")
    else:
        print("  nvidia-smi 不可用，按 Gen1 x8 兜底")

    base = build_storage(links, ram_gib=args.ram, optane_gib=args.optane)
    if args.reserve:
        for g in base.gpus:
            g.vram_reserve = args.reserve << 20
    if args.link:
        vals = [float(x) for x in args.link.split(",")]
        if len(vals) != len(base.gpus):
            print(f"  ! --link 需要 {len(base.gpus)} 个值，忽略")
        else:
            for g, v in zip(base.gpus, vals):
                g.link_bandwidth = int(v * GiB)
            print(f"  [覆盖] 链路带宽设为 {vals} GB/s")

    bw_str = ", ".join(
        f"GPU{g.index} {g.link_bandwidth / GiB:.2f} GiB/s" for g in base.gpus
    )
    print(f"  规划用：{bw_str}")

    print("\n" + "-" * 76)
    print("显存填充（应优先塞满）")
    print("-" * 76)
    plan = plan_placement(CFG, base, fmt)
    print(plan.summary())

    print("\n[对照] 优先级 vs 均匀")
    rp, ru, pp, pu = head_to_head(CFG, base, fmt, tokens=args.tokens, skew=args.skew)
    print(f"  优先级  {rp.tps:8.2f} tok/s")
    print(f"  均匀    {ru.tps:8.2f} tok/s")
    ratio = rp.tps / ru.tps if ru.tps > 0 else float("inf")
    print(f"  >>> {ratio:.3f}x")

    print("\n[分流] 优先级策略下每 token 的字节去向")
    for k in sorted(rp.bytes_moved, key=lambda x: -rp.bytes_moved[x]):
        b = rp.bytes_moved[k]
        tot = sum(rp.bytes_moved.values()) or 1
        print(f"  {k:10s} {b / 1e6:9.2f} MB/token  {b / tot * 100:5.1f}%")

    print("\n" + "-" * 76)
    print("单层作为唯一存储时的上限")
    print("-" * 76)
    per_tok = CFG.per_token_stream_bytes(fmt.bits_per_weight)
    for name, bw in [
        ("显存内部", BANDWIDTH["vram"]),
        ("DDR3 双路(本机)", BANDWIDTH["ram_ddr3_2s"]),
        ("Optane 905P", BANDWIDTH["optane_905p"]),
        ("NVMe Gen4", BANDWIDTH["nvme_gen4"]),
        ("SATA SSD", BANDWIDTH["sata_ssd"]),
        ("HDD", BANDWIDTH["hdd"]),
        ("1GbE", BANDWIDTH["net_1gbe"]),
    ]:
        print(f"  {name:16s} {bw / GiB:7.2f} GiB/s -> {bw / per_tok:8.2f} tok/s")

    print("\n[KV 预设]")
    for name, p in KV_PRESETS.items():
        segs = "  ".join(f"≤{u * 100:.0f}%:{k}b/{v}b" for u, k, v in p.segments)
        print(f"  {name:12s} {segs}")

    print("\n[校验]")
    problems = base.validate()
    for w in problems:
        print(f"  ! {w}")
    if not problems:
        print("  配置自洽")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
