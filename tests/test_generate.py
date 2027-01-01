from __future__ import annotations

import torch

from src.inference.generate import (
    apply_repetition_penalty,
    generate,
    generate_stream,
    quantize_int8,
    sample_next,
    serialized_size_mb,
)
from src.model.transformer import Transformer
from src.tokenizer.bpe import BPETokenizer
from tests.conftest import tiny_config


def test_greedy_cached_equals_uncached() -> None:
    cfg = tiny_config(block_size=32)
    model = Transformer(cfg).eval()
    prompt = [1, 2, 3, 4]
    a = list(generate_stream(model, prompt, 40, temperature=0, use_cache=True))  # crosses block_size
    b = list(generate_stream(model, prompt, 40, temperature=0, use_cache=False))
    assert len(a) == 40
    assert a[:28] == b[:28]  # identical until the cache first slides at block_size


def test_top_k_and_top_p_restrict_support() -> None:
    logits = torch.tensor([[5.0, 4.0, 3.0, -1.0, -2.0]])
    g = torch.Generator().manual_seed(0)
    draws = {int(sample_next(logits, temperature=1.0, top_k=2, top_p=None, generator=g)) for _ in range(200)}
    assert draws <= {0, 1}
    draws = {int(sample_next(logits, temperature=1.0, top_k=None, top_p=0.5, generator=g)) for _ in range(200)}
    assert draws == {0}


def test_repetition_penalty() -> None:
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    out = apply_repetition_penalty(logits, torch.tensor([[0, 1]]), 2.0)
    assert torch.equal(out, torch.tensor([[1.0, -4.0, 1.0]]))


def test_generate_text_and_stats() -> None:
    tok = BPETokenizer.train(["the cat sat on the mat. the dog ran."] * 5, vocab_size=300)
    cfg = tiny_config(vocab_size=tok.vocab_size, block_size=48)
    model = Transformer(cfg)
    text, st = generate(model, tok, "the cat", max_new_tokens=10, seed=0)
    assert text.startswith("the cat")
    assert 1 <= st.new_tokens <= 10 and st.ttft_s > 0


def test_int8_quantization_close_and_smaller() -> None:
    cfg = tiny_config(d_model=128, n_head=4, n_kv_head=2, vocab_size=512)
    model = Transformer(cfg).eval()
    q = quantize_int8(model)
    idx = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        ref = torch.softmax(model(idx).logits, -1)
        out = torch.softmax(q(idx).logits, -1)
    assert (ref - out).abs().max() < 0.05
    assert serialized_size_mb(q) < serialized_size_mb(model)
    fallback = quantize_int8(model, backend="weight_only")
    with torch.no_grad():
        assert (torch.softmax(fallback(idx).logits, -1) - ref).abs().max() < 0.05
