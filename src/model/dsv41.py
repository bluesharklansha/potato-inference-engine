"""
DeepSeek-V4.1-Flash-1017 —— 硬编码架构描述。

本引擎**只**支持这一个模型。不做通用适配，理由与 Strata 对 Qwen3.8 的态度一致：
专用实现才能把 engram / dspark / MLA 这些非标准结构做到位，通用层只会变成
一个把所有模型都当普通 Transformer 处理的抽象垃圾场。

数值全部来自 deepseek-ai/DeepSeek-V4.1-Flash-1017 的 config.json（text_config），
不是估算。
"""

from __future__ import annotations

from dataclasses import dataclass


# --------------------------------------------------------------------------
# 常量：直接抄 config.json，改模型必须改这里，不做"自动探测"
# --------------------------------------------------------------------------

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


@dataclass(frozen=True)
class DSV41Config:
    """text_config 的逐字段映射。字段名与上游一致，便于对账。"""

    vocab_size: int = 129_280
    hidden_size: int = 5_120
    moe_intermediate_size: int = 2_304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1_280
    o_lora_rank: int = 1_024
    o_groups: int = 8

    # MoE：384 路由专家 + 1 共享，每 token 选 6 个
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"

    # 稀疏注意力压缩
    sliding_window: int = 128
    index_topk: int = 512
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)

    # engram：两张巨型 n-gram 嵌入表。这是本引擎最大的存储难点。
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384_006_168, 384_016_682)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256

    # dspark：3 层 MTP 草稿头
    num_nextn_predict_layers: int = 3
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)

    max_position_embeddings: int = 1_048_576

    # ------------------------------------------------------------------
    # 派生量
    # ------------------------------------------------------------------

    @property
    def total_expert_slots(self) -> int:
        """全模型的专家槽位数 = 层数 × 路由专家数。放置算法的基本单位。"""
        return self.num_hidden_layers * self.n_routed_experts

    @property
    def active_experts_per_token(self) -> int:
        """每 token 真正要搬的专家数：6 路由 + 1 共享。"""
        return self.num_experts_per_tok + self.n_shared_experts

    @property
    def params_per_expert(self) -> int:
        """单个路由专家的参数量。

        SwiGLU: gate + up + down，每个都是 h × moe_inter。
        V4.1 没有 expert 级 bias（attention_bias=false，MoE 侧 config 无 bias 字段）。
        """
        h = self.hidden_size
        mi = self.moe_intermediate_size
        return 3 * h * mi

    @property
    def routed_params(self) -> int:
        """全部路由专家参数（跨 40 层）。"""
        return self.params_per_expert * self.n_routed_experts * self.num_hidden_layers

    @property
    def active_routed_params(self) -> int:
        """每 token 激活的路由参数。"""
        return self.params_per_expert * self.num_experts_per_tok * self.num_hidden_layers

    @property
    def activation_ratio(self) -> float:
        """激活比。V4.1 Flash ≈ 1.54%，这是它能在消费级硬件上谈的前提。

        这个数字是整个分层设计的成立基础：如果没有这么低的激活比，
        按 token 流式搬运专家在带宽上根本不可能。
        """
        return self.active_routed_params / self.routed_params

    def expert_bytes(self, bits_per_weight: float) -> int:
        """单个专家在给定量化位宽下的字节数（含 scale 开销忽略不计）。"""
        return int(self.params_per_expert * bits_per_weight / 8)

    def per_token_stream_bytes(self, bits_per_weight: float) -> int:
        """最坏情况下每 token 需要从低层拉取的字节数。

        按"全部激活专家都不在缓存"计算，这是流式路径的带宽上界。
        """
        return self.expert_bytes(bits_per_weight) * self.active_experts_per_token


# --------------------------------------------------------------------------
# 量化格式：只要 Bonsai 三值与常规 IQ/Q 两类
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantFormat:
    """一种量化格式的位宽与解码器标识。

    bits_per_weight 用真实平均位宽，不是标称值——UD 量化是混合精度，
    标称 Q2_K 的实际 bpw 与名义值不同，代码里必须用实测值。
    """

    name: str
    bits_per_weight: float
    kind: str  # "ternary" | "iq" | "fp"
    needs_rotation: bool = False  # Bonsai 的 Hadamard 旋转已折叠进权重

    def expert_bytes(self, cfg: DSV41Config) -> int:
        return cfg.expert_bytes(self.bits_per_weight)


# Bonsai 三值：{-1,0,+1}，每 128 权重一个 FP16 scale，1.75 bpw（含 scale）
BONSAI_PTQ1_0 = QuantFormat(
    name="Bonsai-PTQ1_0", bits_per_weight=1.75, kind="ternary", needs_rotation=True
)
BONSAI_PQ2_0 = QuantFormat(
    name="Bonsai-PQ2_0", bits_per_weight=2.13, kind="ternary", needs_rotation=True
)

# 常规 IQ/Q 格式：以 GGUF 名字为准
IQ_FORMATS = {
    # 冒烟测试用最小格式。注意 part5 的 engram 表 103 GiB 不计入专家 bpw，
    # 所以 1.75 是专家本身的名义位宽，不是"总字节/总参数"。
    "UD-IQ1_S": QuantFormat("UD-IQ1_S", 1.75, "iq"),
    "UD-IQ1_M": QuantFormat("UD-IQ1_M", 1.94, "iq"),
    "UD-IQ2_XXS": QuantFormat("UD-IQ2_XXS", 2.06, "iq"),
    "UD-Q2_K_XL": QuantFormat("UD-Q2_K_XL", 2.56, "iq"),
    "UD-IQ3_XXS": QuantFormat("UD-IQ3_XXS", 3.06, "iq"),
    "UD-IQ3_S": QuantFormat("UD-IQ3_S", 3.44, "iq"),
    "UD-Q3_K_XL": QuantFormat("UD-Q3_K_XL", 3.66, "iq"),
    "UD-Q4_K_XL": QuantFormat("UD-Q4_K_XL", 4.52, "iq"),
    "Q2_K": QuantFormat("Q2_K", 2.96, "iq"),
    "Q3_K_M": QuantFormat("Q3_K_M", 3.91, "iq"),
    "Q2_0": QuantFormat("Q2_0", 2.5625, "iq"),
}

# 原生 FP4 专家：config 里 expert_dtype="fp4"
FP4_EXPERTS = QuantFormat("FP4-native", 4.0, "fp")


def format_by_name(name: str) -> QuantFormat:
    if name.lower().startswith("bonsai"):
        table = {BONSAI_PTQ1_0.name.upper(): BONSAI_PTQ1_0,
                 BONSAI_PQ2_0.name.upper(): BONSAI_PQ2_0}
        key = name.upper()
        if key in table:
            return table[key]
        raise KeyError(f"未知 Bonsai 格式: {name}")
    if name in IQ_FORMATS:
        return IQ_FORMATS[name]
    if name.lower() in ("fp4", "fp4-native"):
        return FP4_EXPERTS
    raise KeyError(f"未知量化格式: {name}（只支持 Bonsai 三值与 IQ/Q）")


# 默认配置单例
CFG = DSV41Config()
