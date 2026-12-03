"""
六层存储的配置模型。

层级定义（用户原始设计，逐条落地）：

  L1  显存 + CPU L1~L3 缓存      多卡友好；**专家跨卡切分，不是层跨卡切分**
  L2  系统内存                   跨 NUMA 节点时，单个专家不跨节点
  L3  傲腾盘作为缓存             可设为 0（本机没有，故默认 0，但接口完整）
  L4  固态作为缓存               可设为 0
  L5  GGUF 存放处                固态时 L4 无意义；机械时 L4 才有意义
  L6  网络                       HTTP / FTP / WebDAV **range 按需拉取**，不是 SMB 挂载

关于 L4 与 L5 的关系：用户说得对——若 L5 本身在 NVMe 上，再加一层 NVMe 缓存
纯属自我欺骗（同一介质，命中率提升为零，只多一次拷贝）。代码里对此做显式校验。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

GiB = 1 << 30


class MediaKind(str, Enum):
    """介质类型。只影响默认策略，不改变层语义。"""

    VRAM = "vram"
    RAM = "ram"
    OPTANE = "optane"
    NVME = "nvme"
    SATA_SSD = "sata_ssd"
    HDD = "hdd"
    NETWORK = "network"
    DISABLED = "disabled"


class SplitPolicy(str, Enum):
    """多卡专家分配策略。

    UNIFORM  —— 按卡数均分专家槽位。
    PRIORITY —— 按实测链路带宽加权分配。

    默认 PRIORITY 而非 UNIFORM，原因：本机两卡链路是 8GB/s vs 2GB/s 的不对称，
    均分会让慢卡成为全局瓶颈、快卡空转。均分只在各卡带宽接近时才是合理默认。
    """

    UNIFORM = "uniform"
    PRIORITY = "priority"


@dataclass
class GpuSpec:
    """一张卡。所有容量单位字节。"""

    index: int
    name: str
    vram_total: int

    # 用户要求的保留显存，默认 0。
    # 用于给其他程序（桌面、浏览器、其他推理任务）留余量。
    vram_reserve: int = 0

    # 实测链路带宽（字节/秒）。启动时由 bandwidth_probe 填入，不信任标称值。
    link_bandwidth: int = 0

    # 该卡所在 NUMA 节点。同节点的卡之间通信延迟低。
    numa_node: int = 0

    # 该卡的专家槽位配额，由 planner 填写
    expert_slots: int = 0

    @property
    def vram_usable(self) -> int:
        """可用于专家的显存 = 总量 - 保留。"""
        return max(0, self.vram_total - self.vram_reserve)


@dataclass
class CacheTier:
    """一个可选的缓存层（L3 / L4）。

    capacity=0 表示该层关闭。用户要求 L3、L4 都可设为 0。
    """

    level: int
    media: MediaKind
    path: str = ""
    capacity: int = 0
    enabled: bool = False

    # 淘汰策略参数
    readahead_bytes: int = 32 << 20  # 预读窗口

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            self.enabled = False
            self.media = MediaKind.DISABLED


@dataclass
class NetworkTier:
    """L6：协议流式拉取。

    用户明确：这是 HTTP/FTP/WebDAV 的 range 请求按需下载，
    不是把网络盘挂成盘符再用普通文件 IO 去读。

    与"下载完整 GGUF"的差别：
    - 允许文件不完整：本地只有部分字节，缺的走网络
    - 用到哪块下哪块：按 GGUF tensor offset 发 range 请求
    - 磁盘满可丢弃：淘汰本地副本，淘汰部分回落到网络重取
    """

    enabled: bool = False
    protocol: str = "http"  # http | ftp | webdav
    base_url: str = ""
    username: str = ""
    password: str = ""

    # 本地持久化目录：已下载的字节存这里。可以为空（全内存）
    cache_dir: str = ""
    cache_capacity: int = 0  # 0 = 不落盘，纯内存

    # 并发 range 请求数
    max_conns: int = 4

    # 单次 range 请求的最小粒度。太小则请求开销主导，太大则失去按需性。
    min_range: int = 4 << 20

    tls_verify: bool = True


@dataclass
class HybridKvPolicy:
    """混合精度 KV Cache。

    用户要求：
    - 提供几个预设
    - 允许自定义"百分之多少的时候用多少 bit"
    - K 与 V 可独立设置（K 通常更重要，给更高精度）
    """

    name: str
    # 分段表：(占上下文比例上界, K 的 bit, V 的 bit)
    # 按比例升序匹配，第一个满足 ratio <= 上界的段生效。
    segments: list[tuple[float, int, int]] = field(default_factory=list)

    def bits_for(self, position_ratio: float) -> tuple[int, int]:
        """给定上下文位置占比（0..1），返回 (k_bits, v_bits)。

        近端给高精度、远端给低精度，是因为注意力对近处 token 更敏感。
        这是这类混合策略的共同直觉，不是本引擎的原创。
        """
        for upper, kb, vb in self.segments:
            if position_ratio <= upper:
                return kb, vb
        # 超出所有段：用最后一段
        return self.segments[-1][1], self.segments[-1][2]


# 预设
KV_PRESETS: dict[str, HybridKvPolicy] = {
    "uniform-f16": HybridKvPolicy(
        "uniform-f16", [(1.0, 16, 16)]
    ),
    "uniform-q8": HybridKvPolicy(
        "uniform-q8", [(1.0, 8, 8)]
    ),
    # K 比 V 精度高：K 参与打分，误差影响更大
    "k-heavy": HybridKvPolicy(
        "k-heavy", [(1.0, 8, 4)]
    ),
    # 近端全精度，远端降到 4bit：长上下文时省显存的主要手段
    "sliding": HybridKvPolicy(
        "sliding",
        [
            (0.25, 16, 16),
            (0.50, 8, 8),
            (0.75, 8, 4),
            (1.00, 4, 4),
        ],
    ),
    # 激进：只在最近 1/8 上下文保留全精度
    "aggressive": HybridKvPolicy(
        "aggressive",
        [
            (0.125, 16, 16),
            (0.375, 8, 8),
            (1.000, 4, 3),
        ],
    ),
}


@dataclass
class StorageConfig:
    """完整的六层配置。"""

    gpus: list[GpuSpec] = field(default_factory=list)
    split_policy: SplitPolicy = SplitPolicy.PRIORITY

    # L1 的 CPU 部分：受 NUMA 约束
    cpu_cache_bytes: int = 0
    numa_nodes: int = 1
    pin_expert_to_numa: bool = True  # 用户要求：专家不跨 NUMA 拆分

    # 可用显存中分给专家权重的比例，其余留给 KV Cache / 激活 / 框架。
    # 0.92 意味着 8 GiB 卡给专家 ~7.4 GiB。
    vram_weight_fraction: float = 0.92

    # L2 系统内存
    ram_bytes: int = 0
    ram_budget: int = 0  # 实际允许引擎使用的量

    # L3 / L4
    optane: CacheTier = field(
        default_factory=lambda: CacheTier(3, MediaKind.DISABLED)
    )
    ssd_cache: CacheTier = field(
        default_factory=lambda: CacheTier(4, MediaKind.DISABLED)
    )

    # L5 GGUF 所在
    gguf_paths: list[str] = field(default_factory=list)
    gguf_media: MediaKind = MediaKind.NVME

    # L6
    network: NetworkTier = field(default_factory=NetworkTier)

    # KV
    kv_policy: HybridKvPolicy = field(
        default_factory=lambda: KV_PRESETS["sliding"]
    )

    def validate(self) -> list[str]:
        """返回问题列表，空表示配置自洽。只报告，不自动修复。"""
        problems: list[str] = []

        if not self.gpus:
            problems.append("没有任何 GPU 被配置为可用")

        if self.split_policy is SplitPolicy.PRIORITY:
            no_link = [g.index for g in self.gpus if g.link_bandwidth <= 0]
            if no_link:
                problems.append(
                    f"PRIORITY 策略要求实测链路带宽，GPU {no_link} 尚未探测"
                )

        # 用户洞察的落地：L5 若已是 SSD，L4 无意义
        if self.ssd_cache.enabled and self.gguf_media in (
            MediaKind.NVME,
            MediaKind.SATA_SSD,
        ):
            problems.append(
                "L5 已在固态上，L4 固态缓存无收益（同介质命中无意义），建议关闭 L4"
            )

        if self.optane.enabled and self.optane.media is not MediaKind.OPTANE:
            problems.append("L3 介质必须是 Optane，否则请改用 L4")

        if self.network.enabled and not self.network.base_url:
            problems.append("L6 已启用但未给 base_url")

        if self.pin_expert_to_numa and self.numa_nodes > 1 and not self.gpus:
            problems.append("多 NUMA 但无 GPU 绑定信息")

        return problems
