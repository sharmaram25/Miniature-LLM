"""Causal self-attention (MHA / GQA) with SDPA or manual kernels, QK-Norm, static KV cache,
and cross-document (packed sequence) masking."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .norm import RMSNorm
from .rope import apply_rope


class KVCache:
    """Static, pre-allocated KV cache shared by all layers.

    ``k[l], v[l]: [B, Hkv, max_len, D]``. ``pos`` is the number of tokens already cached;
    the model advances it once per forward call (after all layers have written).
    """

    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        n_kv_head: int,
        max_len: int,
        head_dim: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (batch_size, n_kv_head, max_len, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.max_len = max_len
        self.pos = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``k, v: [B, Hkv, T, D]`` at ``pos``; return cached ``[B, Hkv, pos+T, D]`` views."""
        t = k.shape[2]
        end = self.pos + t
        if end > self.max_len:
            raise RuntimeError(f"KV cache overflow: {end} > max_len {self.max_len}")
        self.k[layer][:, :, self.pos:end] = k.to(self.k[layer].dtype)
        self.v[layer][:, :, self.pos:end] = v.to(self.v[layer].dtype)
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def reset(self) -> None:
        self.pos = 0


def build_attn_mask(
    t_q: int,
    t_k: int,
    offset: int,
    device: torch.device,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean mask (True = may attend).

    Query ``i`` (absolute position ``offset + i``) sees key ``j`` iff ``j <= offset + i`` and,
    when ``doc_ids: [B, T]`` is given (requires ``offset == 0``), both belong to the same document.
    Returns ``[T_q, T_k]`` or ``[B, 1, T_q, T_k]`` with doc masking.
    """
    q_pos = torch.arange(t_q, device=device)[:, None] + offset
    k_pos = torch.arange(t_k, device=device)[None, :]
    mask = k_pos <= q_pos  # [T_q, T_k]
    if doc_ids is not None:
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # [B, T, T]
        mask = (mask[None] & same_doc)[:, None]  # [B, 1, T, T]
    return mask


class CausalSelfAttention(nn.Module):
    """Multi-head / grouped-query causal attention. ``x: [B, T, C] -> [B, T, C]``."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.use_sdpa = cfg.use_sdpa
        self.use_rope = cfg.pos_type == "rope"
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        self.q_norm: nn.Module | None = None
        self.k_norm: nn.Module | None = None
        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """
        x: [B, T, C]; rope: (cos, sin) each [T, D]; doc_ids: [B, T] or None;
        kv_cache: optional static cache (decoding). Returns [B, T, C].
        """
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)  # [B, Hkv, T, D]
        v = self.v_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)  # [B, Hkv, T, D]

        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope and rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        offset = 0
        if kv_cache is not None:
            offset = kv_cache.pos
            k, v = kv_cache.update(self.layer_idx, k, v)  # [B, Hkv, S, D], S = offset + T
            q = q.to(k.dtype)
            if doc_ids is not None:
                raise ValueError("doc_ids masking is not supported together with a KV cache")

        if self.n_rep > 1:  # GQA: share each KV head across n_rep query heads
            k = k.repeat_interleave(self.n_rep, dim=1)  # [B, H, S, D]
            v = v.repeat_interleave(self.n_rep, dim=1)

        t_k = k.shape[2]
        # Fast path: plain causal self-attention over the full sequence.
        plain_causal = doc_ids is None and offset == 0 and t_k == t
        mask: torch.Tensor | None = None
        if not plain_causal and not (t == 1 and doc_ids is None):
            mask = build_attn_mask(t, t_k, offset, x.device, doc_ids)
        dropout_p = self.dropout if self.training else 0.0

        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=plain_causal
            )  # [B, H, T, D]
        else:
            y = self._manual_attention(q, k, v, mask, plain_causal, dropout_p)

        y = y.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)  # [B, T, C]
        return self.resid_dropout(self.o_proj(y))

    def forward_static(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Fixed-shape single-token decode step (capturable in a CUDA Graph).

        x: [B, 1, C]; rope: (cos, sin) each [1, D]; k_cache/v_cache: [B, Hkv, S, D], written in
        place at ``pos: [1]`` (int64 tensor, no host sync); mask: [1, 1, 1, S] bool
        (True where key index <= pos). Attends over the whole static cache. Returns [B, 1, C].
        """
        b = x.shape[0]
        q = self.q_proj(x).view(b, 1, self.n_head, self.head_dim).transpose(1, 2)  # [B, H, 1, D]
        k = self.k_proj(x).view(b, 1, self.n_kv_head, self.head_dim).transpose(1, 2)  # [B, Hkv, 1, D]
        v = self.v_proj(x).view(b, 1, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope and rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k_cache.index_copy_(2, pos, k.to(k_cache.dtype))
        v_cache.index_copy_(2, pos, v.to(v_cache.dtype))
        kk, vv = k_cache, v_cache
        if self.n_rep > 1:
            kk = kk.repeat_interleave(self.n_rep, dim=1)  # [B, H, S, D]
            vv = vv.repeat_interleave(self.n_rep, dim=1)
        q = q.to(kk.dtype)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)
        else:
            y = self._manual_attention(q, kk, vv, mask, False, 0.0)
        y = y.transpose(1, 2).contiguous().view(b, 1, self.n_head * self.head_dim)
        return self.o_proj(y)

    @staticmethod
    def _manual_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        causal: bool,
        dropout_p: float,
    ) -> torch.Tensor:
        """Reference softmax attention. q: [B, H, T, D], k/v: [B, H, S, D] -> [B, H, T, D]."""
        t, s = q.shape[2], k.shape[2]
        att = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])  # [B, H, T, S]
        if causal:
            mask = build_attn_mask(t, s, 0, q.device)
        if mask is not None:
            att = att.masked_fill(~mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        if dropout_p > 0:
            att = F.dropout(att, p=dropout_p)
        return (att @ v.float()).to(q.dtype)
