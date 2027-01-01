"""Model configuration dataclass with architecture toggles."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

NormType = Literal["rmsnorm", "layernorm"]
PosType = Literal["rope", "learned"]
MLPType = Literal["swiglu", "gelu"]


@dataclass
class ModelConfig:
    """Hyper-parameters and architecture switches for :class:`~src.model.transformer.Transformer`.

    Attention type is implied by ``n_kv_head``: ``n_kv_head == n_head`` is MHA,
    ``1 <= n_kv_head < n_head`` is GQA (``n_kv_head == 1`` is MQA).
    """

    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 6
    d_model: int = 384
    mlp_type: MLPType = "swiglu"
    norm_type: NormType = "rmsnorm"
    pos_type: PosType = "rope"
    qk_norm: bool = False
    z_loss_coef: float = 0.0
    dropout: float = 0.0
    tie_weights: bool = True
    use_sdpa: bool = True
    doc_mask: bool = True
    fused_norm: bool = False
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    mlp_hidden: int | None = None  # None -> 4C (GELU) or ~8C/3 rounded to 64 (SwiGLU)

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_head={self.n_head}")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head={self.n_head} not divisible by n_kv_head={self.n_kv_head}")
        if self.pos_type == "rope" and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        for name, allowed in (
            ("mlp_type", ("swiglu", "gelu")),
            ("norm_type", ("rmsnorm", "layernorm")),
            ("pos_type", ("rope", "learned")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def attention_type(self) -> str:
        if self.n_kv_head == self.n_head:
            return "mha"
        return "mqa" if self.n_kv_head == 1 else "gqa"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**d)
