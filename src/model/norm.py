"""Normalization layers: RMSNorm, LayerNorm, and an optional Triton-fused RMSNorm.

The fused kernel is used only when ``fused=True``, Triton imports, and the input is on CUDA;
otherwise the numerically equivalent PyTorch path runs (automatic fallback).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # silence Triton 3.9 default-change warning

try:  # pragma: no cover - availability depends on the machine
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # ImportError or broken toolchain
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def rms_norm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Reference RMSNorm computed in fp32. ``x: [..., C], weight: [C] -> [..., C]``."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


if HAS_TRITON:

    @triton.jit
    def _rms_fwd_kernel(X, W, Y, RSTD, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _rms_bwd_dx_kernel(DY, X, W, RSTD, DX, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        wdy = w * dy
        c = tl.sum(x * wdy, axis=0) / N
        dx = rstd * (wdy - x * rstd * rstd * c)
        tl.store(DX + row * N + cols, dx.to(DX.dtype.element_ty), mask=mask)

    class _FusedRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[override]
            shape = x.shape
            x2 = x.reshape(-1, shape[-1]).contiguous()
            m, n = x2.shape
            y = torch.empty_like(x2)
            rstd = torch.empty(m, device=x.device, dtype=torch.float32)
            block = triton.next_power_of_2(n)
            _rms_fwd_kernel[(m,)](x2, weight.contiguous(), y, rstd, n, eps, BLOCK=block)
            ctx.save_for_backward(x2, weight, rstd)
            ctx.block = block
            return y.view(shape)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):  # type: ignore[override]
            x2, weight, rstd = ctx.saved_tensors
            m, n = x2.shape
            dy2 = dy.reshape(m, n).contiguous()
            dx = torch.empty_like(x2)
            _rms_bwd_dx_kernel[(m,)](dy2, x2, weight.contiguous(), rstd, dx, n, BLOCK=ctx.block)
            dw = (dy2.float() * x2.float() * rstd[:, None]).sum(dim=0).to(weight.dtype)
            return dx.view(dy.shape), dw, None


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm via Triton when possible, else PyTorch. ``x: [..., C] -> [..., C]``."""
    if HAS_TRITON and x.is_cuda and weight.is_cuda:
        return _FusedRMSNormFn.apply(x, weight, eps)
    return rms_norm_torch(x, weight, eps)


class RMSNorm(nn.Module):
    """Root-mean-square norm (no mean-centering, no bias). ``[..., C] -> [..., C]``."""

    def __init__(self, dim: int, eps: float = 1e-5, fused: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.fused = fused
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return fused_rms_norm(x, self.weight, self.eps)
        return rms_norm_torch(x, self.weight, self.eps)


class LayerNorm(nn.Module):
    """Standard LayerNorm with learnable scale and bias. ``[..., C] -> [..., C]``."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


def build_norm(norm_type: str, dim: int, eps: float = 1e-5, fused: bool = False) -> nn.Module:
    if norm_type == "rmsnorm":
        return RMSNorm(dim, eps, fused=fused)
    if norm_type == "layernorm":
        return LayerNorm(dim, eps)
    raise ValueError(f"unknown norm_type {norm_type!r}")
