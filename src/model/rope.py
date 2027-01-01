"""Positional encodings: Rotary (RoPE) and learned absolute embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE tables using the rotate-half convention.

    Buffers ``cos``/``sin``: ``[max_len, D]`` (fp32, non-persistent).
    """

    def __init__(self, head_dim: int, max_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))  # [D/2]
        t = torch.arange(max_len, dtype=torch.float32)  # [max_len]
        freqs = torch.outer(t, inv_freq)  # [max_len, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_len, D]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self.max_len = max_len

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``positions: [T]`` (int64) -> ``(cos, sin)`` each ``[T, D]``."""
        return self.cos[positions], self.sin[positions]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x: [B, H, T, D]`` with ``cos, sin: [T, D]`` -> ``[B, H, T, D]`` (computed in fp32)."""
    xf = x.float()
    out = xf * cos + _rotate_half(xf) * sin
    return out.to(x.dtype)


class LearnedPositionalEmbedding(nn.Module):
    """Absolute learned position table. ``positions: [T] -> [T, C]``."""

    def __init__(self, max_len: int, dim: int) -> None:
        super().__init__()
        self.max_len = max_len
        self.weight = nn.Parameter(torch.zeros(max_len, dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.weight[positions]  # out-of-range positions raise an indexing error
