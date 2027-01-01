from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.transformer import Transformer
from src.training.optim import build_optimizer, cosine_lr, param_groups
from src.training.train import TrainConfig, load_checkpoint, save_checkpoint, train
from tests.conftest import tiny_config


def test_save_reload_bit_identical_logits(tmp_path: Path) -> None:
    cfg = tiny_config(qk_norm=True, pos_type="learned")
    model = Transformer(cfg).eval()
    # perturb away from init so the test is meaningful
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    idx = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        ref = model(idx).logits
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, step=7, tokenizer_json='{"x": 1}')
    model2, ckpt = load_checkpoint(path)
    model2.eval()
    with torch.no_grad():
        out = model2(idx).logits
    assert torch.equal(out, ref)
    assert ckpt["step"] == 7 and ckpt["tokenizer"] == '{"x": 1}'
    assert model2.lm_head.weight.data_ptr() == model2.tok_emb.weight.data_ptr()  # tying survives
    assert not (tmp_path / "ckpt.pt.tmp").exists()


def test_weight_decay_groups() -> None:
    model = Transformer(tiny_config(norm_type="layernorm"))
    decay, no_decay = param_groups(model, 0.1)
    assert all(p.ndim >= 2 for p in decay["params"])
    assert all(p.ndim < 2 for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0
    n = sum(p.numel() for g in (decay, no_decay) for p in g["params"])
    assert n == model.num_params()
    opt = build_optimizer(model, 1e-3, 0.1, device_type="cpu")
    assert len(opt.param_groups) == 2


def test_cosine_schedule() -> None:
    lrs = [cosine_lr(s, 10, 100, 1.0, 0.1) for s in range(120)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[10:100], lrs[11:100]))  # monotone decay
    assert lrs[100] == pytest.approx(0.1) and lrs[119] == pytest.approx(0.1)


def _synthetic_data(d: Path, vocab: int = 97, n_tokens: int = 6000) -> None:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name, n in (("train.bin", n_tokens), ("val.bin", n_tokens // 4)):
        arr = rng.integers(0, vocab - 1, size=n).astype(np.uint16)
        arr[:: 37] = vocab - 1  # EOT every 37 tokens
        arr.tofile(d / name)
    (d / "meta.json").write_text(json.dumps({"vocab_size": vocab, "eot_id": vocab - 1}))


def _tcfg(tmp: Path, name: str, steps: int) -> TrainConfig:
    return TrainConfig(
        data_dir=str(tmp / "data"), out_dir=str(tmp / name), log_dir=str(tmp / "runs" / name),
        micro_batch_size=2, grad_accum_steps=2, max_steps=steps, warmup_steps=2, lr=1e-3, min_lr=1e-4,
        eval_interval=3, eval_iters=2, log_interval=1, save_interval=3, amp_dtype="fp32", device="cpu",
    )


def test_resume_is_exact(tmp_path: Path) -> None:
    """6 steps straight == 3 steps, then resume for 3 more (identical weights)."""
    _synthetic_data(tmp_path / "data")
    cfg = tiny_config(block_size=32)

    straight = _tcfg(tmp_path, "straight", 6)
    train(cfg, straight, verbose=False)
    ref, _ = load_checkpoint(tmp_path / "straight" / "last.pt")

    part = _tcfg(tmp_path, "resumed", 3)
    train(cfg, part, verbose=False)
    part.max_steps = 6
    summary = train(cfg, part, resume=True, verbose=False)
    got, ckpt = load_checkpoint(tmp_path / "resumed" / "last.pt")

    assert ckpt["step"] == 6 and summary["steps"] == 6
    for (n, a), (_, b) in zip(ref.state_dict().items(), got.state_dict().items()):
        assert torch.equal(a, b), f"{n} differs after resume"
    rows = (tmp_path / "runs" / "resumed" / "train_log.csv").read_text().strip().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == ["1", "2", "3", "4", "5", "6"]
    assert (tmp_path / "resumed" / "best.pt").exists()
    assert json.loads((tmp_path / "runs" / "resumed" / "summary.json").read_text())["steps"] == 6
