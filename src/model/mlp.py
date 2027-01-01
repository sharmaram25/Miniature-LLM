"""Feed-forward blocks: SwiGLU and standard GELU MLP (parameter-matched by default)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def default_hidden(mlp_type: str, d_model: int) -> int:
    """GELU: 4C. SwiGLU: 8C/3 rounded up to a multiple of 64 (≈ same params: 3*C*h ≈ 2*C*4C)."""
    if mlp_type == "gelu":
        return 4 * d_model
    h = int(8 * d_model / 3)
    return ((h + 63) // 64) * 64


class SwiGLU(nn.Module):
    """``down(silu(gate(x)) * up(x))``. ``[B, T, C] -> [B, T, C]``."""

    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class GeluMLP(nn.Module):
    """``down(gelu(up(x)))``. ``[B, T, C] -> [B, T, C]``."""

    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.gelu(self.up(x), approximate="tanh")))


def build_mlp(mlp_type: str, d_model: int, hidden: int | None = None, dropout: float = 0.0) -> nn.Module:
    hidden = hidden or default_hidden(mlp_type, d_model)
    if mlp_type == "swiglu":
        return SwiGLU(d_model, hidden, dropout)
    if mlp_type == "gelu":
        return GeluMLP(d_model, hidden, dropout)
    raise ValueError(f"unknown mlp_type {mlp_type!r}")
