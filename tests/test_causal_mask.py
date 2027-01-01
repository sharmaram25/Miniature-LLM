"""Changing any future token t > i must not change logits at position i."""
from __future__ import annotations

import pytest
import torch

from src.model.transformer import Transformer
from tests.conftest import tiny_config


@pytest.mark.parametrize("use_sdpa", [True, False])
@pytest.mark.parametrize("pos_type", ["rope", "learned"])
@pytest.mark.parametrize("n_kv_head", [4, 2])
def test_future_tokens_do_not_leak(use_sdpa: bool, pos_type: str, n_kv_head: int) -> None:
    cfg = tiny_config(use_sdpa=use_sdpa, pos_type=pos_type, n_kv_head=n_kv_head, qk_norm=True)
    model = Transformer(cfg).eval()
    t = 24
    idx = torch.randint(0, cfg.vocab_size, (2, t))
    with torch.no_grad():
        base = model(idx).logits
        for i in [0, 5, 11, t - 2]:
            corrupted = idx.clone()
            corrupted[:, i + 1 :] = torch.randint(0, cfg.vocab_size, (2, t - i - 1))
            out = model(corrupted).logits
            diff = (out[:, : i + 1] - base[:, : i + 1]).abs().max().item()
            assert diff <= 1e-6, f"position <= {i} changed by {diff} after editing future tokens"
            # Sanity: later positions *should* generally change.
            assert (out[:, i + 1 :] - base[:, i + 1 :]).abs().max().item() > 0


def test_sdpa_matches_manual_attention() -> None:
    cfg_a = tiny_config(use_sdpa=True)
    cfg_b = tiny_config(use_sdpa=False)
    model_a = Transformer(cfg_a).eval()
    model_b = Transformer(cfg_b).eval()
    model_b.load_state_dict(model_a.state_dict())
    idx = torch.randint(0, cfg_a.vocab_size, (2, 20))
    with torch.no_grad():
        torch.testing.assert_close(model_a(idx).logits, model_b(idx).logits, atol=1e-5, rtol=1e-5)
