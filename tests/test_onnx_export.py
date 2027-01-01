"""The exported ONNX decode step must match PyTorch's decode_static (skipped without onnxruntime)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from src.inference.onnx_export import export, verify  # noqa: E402
from src.model.transformer import Transformer  # noqa: E402
from tests.conftest import tiny_config  # noqa: E402


@pytest.mark.parametrize("pos_type,n_kv_head", [("rope", 2), ("learned", 4)])
def test_onnx_decode_step_matches_pytorch(tmp_path: Path, pos_type: str, n_kv_head: int) -> None:
    torch.manual_seed(0)
    model = Transformer(tiny_config(block_size=32, pos_type=pos_type, n_kv_head=n_kv_head, qk_norm=True)).eval()
    path = export(model, tmp_path / "step.onnx")
    report = verify(model, path, n_steps=32)  # fills the whole static cache
    assert report["max_abs_logit_err"] < 1e-4
    assert report["top1_agreement"] == 1.0
