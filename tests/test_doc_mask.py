"""Packed sequences: tokens must not attend across document boundaries."""
from __future__ import annotations

import pytest
import torch

from src.model.attention import build_attn_mask
from src.model.transformer import Transformer
from tests.conftest import tiny_config


def _packed(vocab: int, len_a: int, len_b: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.randint(0, vocab, (1, len_a + len_b))
    doc_ids = torch.cat([torch.zeros(len_a, dtype=torch.long), torch.ones(len_b, dtype=torch.long)])[None]
    return idx, doc_ids


def test_mask_structure() -> None:
    doc_ids = torch.tensor([[0, 0, 0, 1, 1]])
    m = build_attn_mask(5, 5, 0, torch.device("cpu"), doc_ids)[0, 0]
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(m, expected)


@pytest.mark.parametrize("use_sdpa", [True, False])
@pytest.mark.parametrize("pos_type", ["rope", "learned"])
def test_second_doc_independent_of_first(use_sdpa: bool, pos_type: str) -> None:
    cfg = tiny_config(use_sdpa=use_sdpa, pos_type=pos_type, doc_mask=True)
    model = Transformer(cfg).eval()
    len_a, len_b = 10, 12
    idx, doc_ids = _packed(cfg.vocab_size, len_a, len_b)
    with torch.no_grad():
        base = model(idx, doc_ids=doc_ids).logits
        other = idx.clone()
        other[:, :len_a] = torch.randint(0, cfg.vocab_size, (1, len_a))  # rewrite document A
        out = model(other, doc_ids=doc_ids).logits
    diff = (out[:, len_a:] - base[:, len_a:]).abs().max().item()
    assert diff <= 1e-6, f"document B logits changed by {diff} when document A changed"


def test_without_doc_mask_documents_do_leak() -> None:
    cfg = tiny_config(doc_mask=False)
    model = Transformer(cfg).eval()
    idx, doc_ids = _packed(cfg.vocab_size, 10, 12)
    with torch.no_grad():
        base = model(idx, doc_ids=doc_ids).logits
        other = idx.clone()
        other[:, :10] = (other[:, :10] + 1) % cfg.vocab_size
        out = model(other, doc_ids=doc_ids).logits
    assert (out[:, 10:] - base[:, 10:]).abs().max().item() > 1e-4


def test_rope_packed_doc_matches_isolated_doc() -> None:
    """With RoPE (relative), doc B packed at an offset equals doc B run alone."""
    cfg = tiny_config(pos_type="rope", doc_mask=True)
    model = Transformer(cfg).eval()
    len_a, len_b = 9, 11
    idx, doc_ids = _packed(cfg.vocab_size, len_a, len_b)
    with torch.no_grad():
        packed = model(idx, doc_ids=doc_ids).logits[:, len_a:]
        alone = model(idx[:, len_a:]).logits
    torch.testing.assert_close(packed, alone, atol=1e-4, rtol=1e-4)
