from __future__ import annotations

import pytest
import torch

from src.model.transformer import Transformer
from tests.conftest import tiny_config


@pytest.mark.parametrize(
    "overrides",
    [
        dict(),
        dict(norm_type="layernorm", pos_type="learned", mlp_type="gelu", n_kv_head=4),
        dict(qk_norm=True, z_loss_coef=1e-4),
    ],
)
def test_all_params_receive_finite_nonzero_grads(overrides: dict) -> None:
    cfg = tiny_config(**overrides)
    model = Transformer(cfg).train()
    idx = torch.randint(0, cfg.vocab_size, (4, 32))
    doc_ids = (torch.arange(32) >= 16).long().expand(4, 32)
    out = model(idx[:, :-1], targets=idx[:, 1:], doc_ids=doc_ids[:, :-1])
    assert out.loss is not None
    out.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} has no grad"
        assert torch.isfinite(p.grad).all(), f"{name} has non-finite grad"
        assert p.grad.abs().sum() > 0, f"{name} has all-zero grad"


def test_z_loss_is_added() -> None:
    cfg = tiny_config(z_loss_coef=1e-2)
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(idx, targets=idx)
    assert out.z_loss is not None and out.z_loss > 0
    torch.testing.assert_close(out.loss, out.ce_loss + out.z_loss)


def test_gradient_checkpointing_matches() -> None:
    cfg = tiny_config()
    model = Transformer(cfg).train()
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    model(idx, targets=idx).loss.backward()
    g_ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    model.gradient_checkpointing = True
    model(idx, targets=idx).loss.backward()
    for n, p in model.named_parameters():
        torch.testing.assert_close(p.grad, g_ref[n], atol=1e-6, rtol=1e-5)


def test_single_batch_overfit() -> None:
    cfg = tiny_config(n_layer=2, d_model=64, n_head=4, n_kv_head=2)
    model = Transformer(cfg).train()
    idx = torch.randint(0, cfg.vocab_size, (4, 33))
    x, y = idx[:, :-1], idx[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    losses = []
    for _ in range(50):
        loss = model(x, targets=y).loss
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.25 * losses[0], f"loss {losses[0]:.3f} -> {losses[-1]:.3f} did not drop sharply"
