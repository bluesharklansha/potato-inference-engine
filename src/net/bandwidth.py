"""
链路带宽探测。

为什么不信任 nvidia-smi 的标称值：本机两块 CMP 40HX 报告
  GPU0: gen.max=2, gen.current=1, width.max=16, width.current=8
  GPU1: gen.max=1, gen.current=1, width.max=16, width.current=8
标称 x16、实际 x8，且降到了 Gen1。按标称算规划会高估 4 倍带宽。

更要命的是这台机器链路会**漂移**：踢到机器 → 蓝屏 → 重启后带宽掉了。
所以带宽必须在每次启动时实测，不能缓存到配置文件里。
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass


# PCIe 每 lane 的编码后带宽（GB/s）。8b/10b 用于 Gen1/2，128b/130b 用于 Gen3+。
_PCIE_LANE_BW = {
    1: 0.25,   # 2.5 GT/s * 0.8 / 8
    2: 0.50,   # 5.0 GT/s * 0.8 / 8
    3: 0.985,  # 8.0 GT/s * 128/130 / 8
    4: 1.969,  # 16.0 GT/s
    5: 3.938,  # 32.0 GT/s
    6: 7.877,  # 64.0 GT/s
}


@dataclass
class LinkInfo:
    index: int
    gen_current: int
    gen_max: int
    width_current: int
    width_max: int
    name: str = ""

    @property
    def bandwidth_bytes(self) -> int:
        """按**当前**协商状态算理论带宽。

        用 gen_current 而不是 gen_max，因为降速就是现实。
        """
        lane = _PCIE_LANE_BW.get(self.gen_current, 0.25)
        return int(lane * self.width_current * (1 << 30))

    @property
    def degraded(self) -> bool:
        """是否低于硬件标称。降级要在启动日志里明确告警。"""
        return (
            self.gen_current < self.gen_max
            or self.width_current < self.width_max
        )

    def describe(self) -> str:
        s = (
            f"GPU{self.index} {self.name}: "
            f"Gen{self.gen_current} x{self.width_current} "
            f"({self.bandwidth_bytes / (1 << 30):.2f} GiB/s)"
        )
        if self.degraded:
            s += (
                f"  [降级! 标称 Gen{self.gen_max} x{self.width_max}，"
                f"理论 {( _PCIE_LANE_BW.get(self.gen_max, 0) * self.width_max):.2f} GiB/s]"
            )
        return s


def probe_links() -> list[LinkInfo]:
    """调 nvidia-smi 读当前链路状态。找不到则返回空表。"""
    query = (
        "index,name,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max"
    )
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []

    if out.returncode != 0:
        return []

    links: list[LinkInfo] = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            links.append(
                LinkInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    gen_current=int(re.sub(r"\D", "", parts[2]) or 0),
                    gen_max=int(re.sub(r"\D", "", parts[3]) or 0),
                    width_current=int(re.sub(r"\D", "", parts[4]) or 0),
                    width_max=int(re.sub(r"\D", "", parts[5]) or 0),
                )
            )
        except ValueError:
            continue
    return links


def recommend_policy(links: list[LinkInfo], threshold: float = 1.5):
    """按实测带宽差异推荐分配策略。

    差异超过 threshold 倍 → PRIORITY。
    否则均分就够，别过度设计。
    """
    from ..tiers.config import SplitPolicy

    if len(links) < 2:
        return SplitPolicy.UNIFORM, "单卡，策略无关"

    bws = [l.bandwidth_bytes for l in links if l.bandwidth_bytes > 0]
    if len(bws) < 2:
        return SplitPolicy.PRIORITY, "链路带宽未知，保守选优先级"

    ratio = max(bws) / min(bws)
    if ratio >= threshold:
        return (
            SplitPolicy.PRIORITY,
            f"链路带宽差异 {ratio:.2f}x（≥{threshold}x），均分会浪费快卡带宽",
        )
    return SplitPolicy.UNIFORM, f"链路带宽接近（{ratio:.2f}x），均分即可"
