from __future__ import annotations

import itertools

import pytest
import torch

from src.model.attention import CausalSelfAttention
from src.model.mlp import build_mlp, default_hidden
from src.model.norm import build_norm
from src.model.rope import LearnedPositionalEmbedding, RotaryEmbedding, apply_rope
from src.model.transformer import Transformer
from tests.conftest import tiny_config

COMBOS = list(
    itertools.product(
        [4, 2, 1],  # n_kv_head: MHA, GQA, MQA
        ["swiglu", "gelu"],
        ["rmsnorm", "layernorm"],
        ["rope", "learned"],
    )
)


@pytest.mark.parametrize("n_kv_head,mlp_type,norm_type,pos_type", COMBOS)
def test_model_output_shapes(n_kv_head: int, mlp_type: str, norm_type: str, pos_type: str) -> None:
    cfg = tiny_config(n_kv_head=n_kv_head, mlp_type=mlp_type, norm_type=norm_type, pos_type=pos_type, qk_norm=True)
    model = Transformer(cfg)
    b, t = 3, 17
    idx = torch.randint(0, cfg.vocab_size, (b, t))
    out = model(idx, targets=idx)
    assert out.logits.shape == (b, t, cfg.vocab_size)
    assert out.loss is not None and out.loss.ndim == 0 and torch.isfinite(out.loss)


@pytest.mark.parametrize("use_sdpa", [True, False])
@pytest.mark.parametrize("n_kv_head", [4, 2])
def test_attention_shapes(use_sdpa: bool, n_kv_head: int) -> None:
    cfg = tiny_config(n_kv_head=n_kv_head, use_sdpa=use_sdpa)
    attn = CausalSelfAttention(cfg, 0)
    x = torch.randn(2, 9, cfg.d_model)
    rope = RotaryEmbedding(cfg.head_dim, cfg.block_size)(torch.arange(9))
    assert attn(x, rope).shape == x.shape
    assert attn.k_proj.out_features == n_kv_head * cfg.head_dim


@pytest.mark.parametrize("mlp_type", ["swiglu", "gelu"])
def test_mlp_shapes_and_param_match(mlp_type: str) -> None:
    c = 96
    mlp = build_mlp(mlp_type, c)
    assert mlp(torch.randn(2, 5, c)).shape == (2, 5, c)
    # SwiGLU and GELU are parameter-matched within ~5% for fair ablations.
    n_gelu = 2 * c * default_hidden("gelu", c)
    n = sum(p.numel() for p in mlp.parameters())
    assert abs(n - n_gelu) / n_gelu < 0.05


@pytest.mark.parametrize("norm_type", ["rmsnorm", "layernorm"])
def test_norm_shapes(norm_type: str) -> None:
    norm = build_norm(norm_type, 32)
    x = torch.randn(2, 7, 32) * 5 + 3
    y = norm(x)
    assert y.shape == x.shape
    if norm_type == "rmsnorm":
        torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(2, 7), atol=1e-3, rtol=1e-3)
    else:
        torch.testing.assert_close(y.mean(-1), torch.zeros(2, 7), atol=1e-4, rtol=0)


def test_rope_and_learned_shapes() -> None:
    rope = RotaryEmbedding(head_dim=8, max_len=32)
    cos, sin = rope(torch.arange(5))
    assert cos.shape == sin.shape == (5, 8)
    q = torch.randn(2, 3, 5, 8)
    q_rot = apply_rope(q, cos, sin)
    assert q_rot.shape == q.shape
    # Rotation preserves per-pair norms.
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    pe = LearnedPositionalEmbedding(32, 16)
    assert pe(torch.arange(5)).shape == (5, 16)


def test_rope_is_relative() -> None:
    """<rope(q, m), rope(k, n)> depends only on m - n."""
    rope = RotaryEmbedding(head_dim=8, max_len=64)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(m: int, n: int) -> torch.Tensor:
        cm, sm = rope(torch.tensor([m]))
        cn, sn = rope(torch.tensor([n]))
        return (apply_rope(q, cm, sm) * apply_rope(k, cn, sn)).sum()

    torch.testing.assert_close(score(10, 3), score(40, 33), atol=1e-5, rtol=1e-5)


def test_weight_tying_and_param_count() -> None:
    cfg = tiny_config()
    model = Transformer(cfg)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    assert model.num_params() == sum(p.numel() for p in model.parameters())
    assert model.num_params(non_embedding=True) == model.num_params() - cfg.vocab_size * cfg.d_model
    assert model.param_breakdown()["total"] == model.num_params()
