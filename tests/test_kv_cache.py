"""KV-cached incremental decoding must match a full forward pass (fp32, atol 1e-4)."""
from __future__ import annotations

import pytest
import torch

from src.model.transformer import Transformer
from tests.conftest import tiny_config


@pytest.mark.parametrize("use_sdpa", [True, False])
@pytest.mark.parametrize("pos_type", ["rope", "learned"])
@pytest.mark.parametrize("n_kv_head", [4, 2, 1])
def test_stepwise_decoding_matches_full_forward(use_sdpa: bool, pos_type: str, n_kv_head: int) -> None:
    cfg = tiny_config(use_sdpa=use_sdpa, pos_type=pos_type, n_kv_head=n_kv_head, qk_norm=True)
    model = Transformer(cfg).eval()
    b, t = 2, 20
    idx = torch.randint(0, cfg.vocab_size, (b, t))
    with torch.no_grad():
        full = model(idx).logits  # [B, T, V]
        cache = model.new_kv_cache(b)
        steps = [model(idx[:, i : i + 1], kv_cache=cache).logits for i in range(t)]
    stepwise = torch.cat(steps, dim=1)
    assert cache.pos == t
    torch.testing.assert_close(stepwise, full, atol=1e-4, rtol=0)


@pytest.mark.parametrize("use_sdpa", [True, False])
def test_prefill_then_decode_matches_full_forward(use_sdpa: bool) -> None:
    cfg = tiny_config(use_sdpa=use_sdpa)
    model = Transformer(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        full = model(idx).logits
        cache = model.new_kv_cache(1)
        prefill = model(idx[:, :7], kv_cache=cache).logits  # chunked prefill
        chunk = model(idx[:, 7:10], kv_cache=cache).logits  # multi-token chunk with offset
        rest = [model(idx[:, i : i + 1], kv_cache=cache).logits for i in range(10, 16)]
    torch.testing.assert_close(torch.cat([prefill, chunk, *rest], dim=1), full, atol=1e-4, rtol=0)


def test_cache_overflow_raises() -> None:
    cfg = tiny_config()
    model = Transformer(cfg).eval()
    cache = model.new_kv_cache(1, max_len=4)
    with torch.no_grad():
        model(torch.zeros(1, 4, dtype=torch.long), kv_cache=cache)
        with pytest.raises(RuntimeError):
            model(torch.zeros(1, 1, dtype=torch.long), kv_cache=cache)
