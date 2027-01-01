from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import ModelConfig  # noqa: E402


def tiny_config(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=97,
        block_size=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        mlp_type="swiglu",
        norm_type="rmsnorm",
        pos_type="rope",
        qk_norm=False,
        z_loss_coef=0.0,
        dropout=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)
