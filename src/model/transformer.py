"""Decoder-only Transformer: pre-norm blocks, weight tying, optional logit Z-loss."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import CausalSelfAttention, KVCache
from .config import ModelConfig
from .mlp import build_mlp
from .norm import build_norm
from .rope import LearnedPositionalEmbedding, RotaryEmbedding


class ModelOutput(NamedTuple):
    logits: torch.Tensor  # [B, T, V]
    loss: torch.Tensor | None  # ce_loss + z_loss (scalar)
    ce_loss: torch.Tensor | None  # cross-entropy (scalar)
    z_loss: torch.Tensor | None  # z_loss_coef * mean(logsumexp(logits)^2) (scalar)


class Block(nn.Module):
    """Pre-norm residual block. ``x: [B, T, C] -> [B, T, C]``."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = build_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps, cfg.fused_norm)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.norm2 = build_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps, cfg.fused_norm)
        self.mlp = build_mlp(cfg.mlp_type, cfg.d_model, cfg.mlp_hidden, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope, doc_ids, kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Decoder-only language model. ``idx: [B, T] (int64) -> logits [B, T, V]``."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb: LearnedPositionalEmbedding | None = None
        self.rope: RotaryEmbedding | None = None
        if cfg.pos_type == "learned":
            self.pos_emb = LearnedPositionalEmbedding(cfg.block_size, cfg.d_model)
        else:
            self.rope = RotaryEmbedding(cfg.head_dim, cfg.block_size, cfg.rope_theta)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm_f = build_norm(cfg.norm_type, cfg.d_model, cfg.norm_eps, cfg.fused_norm)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)  # GPT-2 style scaled residual init
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> ModelOutput:
        """
        idx: [B, T] token ids; targets: [B, T] (-1 = ignore) or None;
        doc_ids: [B, T] document index per token for packed-sequence masking (ignored if
        ``cfg.doc_mask`` is False); kv_cache: static cache for incremental decoding.
        """
        _, t = idx.shape
        offset = kv_cache.pos if kv_cache is not None else 0
        if offset + t > self.cfg.block_size:
            raise ValueError(f"sequence length {offset + t} exceeds block_size {self.cfg.block_size}")
        positions = torch.arange(offset, offset + t, device=idx.device)  # [T]
        if not self.cfg.doc_mask:
            doc_ids = None

        x = self.tok_emb(idx)  # [B, T, C]
        if self.pos_emb is not None:
            x = x + self.pos_emb(positions)
        rope = self.rope(positions) if self.rope is not None else None
        x = self.drop(x)

        use_ckpt = self.gradient_checkpointing and self.training and kv_cache is None
        for block in self.blocks:
            if use_ckpt:
                x = checkpoint(block, x, rope, doc_ids, None, use_reentrant=False)
            else:
                x = block(x, rope, doc_ids, kv_cache)
        if kv_cache is not None:
            kv_cache.pos += t

        x = self.norm_f(x)
        logits = self.lm_head(x)  # [B, T, V]

        if targets is None:
            return ModelOutput(logits, None, None, None)
        logits_f = logits.float()
        ce = F.cross_entropy(logits_f.view(-1, logits_f.size(-1)), targets.reshape(-1), ignore_index=-1)
        z = torch.zeros((), device=idx.device)
        if self.cfg.z_loss_coef > 0:
            valid = targets.reshape(-1) != -1
            lse = torch.logsumexp(logits_f.view(-1, logits_f.size(-1)), dim=-1)  # [B*T]
            z = self.cfg.z_loss_coef * lse[valid].pow(2).mean()
        return ModelOutput(logits, ce + z, ce, z)

    @torch.no_grad()
    def decode_static(self, idx: torch.Tensor, pos: torch.Tensor, kv_cache: KVCache) -> torch.Tensor:
        """Fixed-shape decode of one token per sequence; safe to capture in a CUDA Graph.

        idx: [B, 1] token ids; pos: [1] int64 position (tensor, so no host sync); kv_cache: static
        cache whose ``max_len`` is the attention width. Does *not* advance ``kv_cache.pos`` (the
        caller owns the position). Returns next-token logits [B, V].
        """
        s = kv_cache.max_len
        mask = (torch.arange(s, device=idx.device) <= pos).view(1, 1, 1, s)  # [1, 1, 1, S]
        x = self.tok_emb(idx)  # [B, 1, C]
        if self.pos_emb is not None:
            x = x + self.pos_emb(pos)
        rope = self.rope(pos) if self.rope is not None else None
        for i, block in enumerate(self.blocks):
            x = x + block.attn.forward_static(block.norm1(x), rope, kv_cache.k[i], kv_cache.v[i], pos, mask)
            x = x + block.mlp(block.norm2(x))
        return self.lm_head(self.norm_f(x))[:, -1]

    def new_kv_cache(
        self,
        batch_size: int,
        max_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        p = self.tok_emb.weight
        return KVCache(
            n_layer=self.cfg.n_layer,
            batch_size=batch_size,
            n_kv_head=self.cfg.n_kv_head,
            max_len=max_len or self.cfg.block_size,
            head_dim=self.cfg.head_dim,
            device=device or p.device,
            dtype=dtype or p.dtype,
        )

    def num_params(self, non_embedding: bool = False) -> int:
        """Unique parameter count (tied weights counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def param_breakdown(self) -> dict[str, int]:
        out: dict[str, int] = {"embedding": self.tok_emb.weight.numel()}
        if self.pos_emb is not None:
            out["pos_embedding"] = self.pos_emb.weight.numel()
        out["attention"] = sum(p.numel() for b in self.blocks for p in b.attn.parameters())
        out["mlp"] = sum(p.numel() for b in self.blocks for p in b.mlp.parameters())
        out["norms"] = sum(
            p.numel() for b in self.blocks for n in (b.norm1, b.norm2) for p in n.parameters()
        ) + sum(p.numel() for p in self.norm_f.parameters())
        if not self.cfg.tie_weights:
            out["lm_head"] = self.lm_head.weight.numel()
        out["total"] = self.num_params()
        return out
