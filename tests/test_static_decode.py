"""Fixed-shape decoding (decode_static) and its CUDA-Graph capture must match eager decoding."""
from __future__ import annotations

import pytest
import torch

from src.inference.generate import CUDAGraphDecoder, generate_stream
from src.model.transformer import Transformer
from tests.conftest import tiny_config


@pytest.mark.parametrize("use_sdpa", [True, False])
@pytest.mark.parametrize("pos_type", ["rope", "learned"])
@pytest.mark.parametrize("n_kv_head", [4, 2])
def test_decode_static_matches_full_forward(use_sdpa: bool, pos_type: str, n_kv_head: int) -> None:
    cfg = tiny_config(use_sdpa=use_sdpa, pos_type=pos_type, n_kv_head=n_kv_head, qk_norm=True, block_size=32)
    model = Transformer(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 20))
    with torch.no_grad():
        full = model(idx).logits  # [1, T, V]
        cache = model.new_kv_cache(1)
        model(idx[:, :6], kv_cache=cache)  # eager prefill of 6 tokens
        steps = []
        for i in range(6, 20):
            steps.append(model.decode_static(idx[:, i : i + 1], torch.tensor([cache.pos]), cache))
            cache.pos += 1
    torch.testing.assert_close(torch.stack(steps, dim=1), full[:, 6:], atol=1e-4, rtol=0)


def test_static_generation_matches_eager_on_cpu() -> None:
    model = Transformer(tiny_config(block_size=32)).eval()
    a = list(generate_stream(model, [1, 2, 3], 45, temperature=0, decode="eager"))
    b = list(generate_stream(model, [1, 2, 3], 45, temperature=0, decode="static"))
    assert a == b and len(a) == 45  # crosses the block_size slide


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("n_kv_head", [4, 2])
def test_cuda_graph_matches_eager(n_kv_head: int) -> None:
    torch.manual_seed(0)
    model = Transformer(tiny_config(block_size=32, n_kv_head=n_kv_head, qk_norm=True)).cuda().eval()
    idx = torch.randint(0, model.cfg.vocab_size, (1, 24), device="cuda")
    with torch.no_grad():
        full = model(idx).logits
    dec = CUDAGraphDecoder(model)
    with torch.no_grad():
        model(idx[:, :4], kv_cache=dec.cache)
        steps = []
        for i in range(4, 24):
            steps.append(dec.step(idx[:, i], dec.cache.pos).clone())
            dec.cache.pos += 1
    torch.testing.assert_close(torch.stack(steps, dim=1), full[:, 4:], atol=1e-4, rtol=0)
    a = list(generate_stream(model, [5, 6, 7], 50, temperature=0, decode="eager"))
    b = list(generate_stream(model, [5, 6, 7], 50, temperature=0, decode="cuda_graph"))
    assert a == b
