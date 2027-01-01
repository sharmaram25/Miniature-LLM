from __future__ import annotations

import pytest
import torch

from src.model import norm as norm_mod
from src.model.norm import RMSNorm, fused_rms_norm, rms_norm_torch

CUDA_TRITON = norm_mod.HAS_TRITON and torch.cuda.is_available()


def test_fallback_on_cpu_matches_reference() -> None:
    x = torch.randn(4, 7, 48, requires_grad=True)
    w = torch.randn(48, requires_grad=True)
    y = fused_rms_norm(x, w, 1e-5)  # CPU tensors -> PyTorch path
    torch.testing.assert_close(y, rms_norm_torch(x, w, 1e-5))
    y.sum().backward()
    assert x.grad is not None and w.grad is not None


def test_fallback_when_triton_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(norm_mod, "HAS_TRITON", False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = RMSNorm(32, fused=True).to(device)
    x = torch.randn(3, 5, 32, device=device)
    torch.testing.assert_close(layer(x), rms_norm_torch(x, layer.weight, layer.eps))


@pytest.mark.skipif(not CUDA_TRITON, reason="Triton + CUDA not available")
@pytest.mark.parametrize("n", [64, 384, 1000])
def test_triton_forward_backward_parity(n: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 33, n, device="cuda", requires_grad=True)
    w = (torch.randn(n, device="cuda") * 0.5 + 1).requires_grad_(True)
    dy = torch.randn(6, 33, n, device="cuda")

    y_ref = rms_norm_torch(x, w, 1e-5)
    (y_ref * dy).sum().backward()
    gx_ref, gw_ref = x.grad.clone(), w.grad.clone()
    x.grad, w.grad = None, None

    y = fused_rms_norm(x, w, 1e-5)
    (y * dy).sum().backward()
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, gx_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w.grad, gw_ref, atol=1e-3, rtol=1e-4)


@pytest.mark.skipif(not CUDA_TRITON, reason="Triton + CUDA not available")
def test_triton_bf16() -> None:
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(fused_rms_norm(x, w), rms_norm_torch(x, w, 1e-5), atol=2e-2, rtol=2e-2)
