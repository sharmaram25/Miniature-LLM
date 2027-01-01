from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import DeterministicBatcher, PackedTokenDataset, build_batchers, doc_ids_from_tokens

EOT = 99


def _write_stream(path: Path, n_docs: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n_docs):
        parts.append([EOT])
        parts.append(rng.integers(0, 90, size=int(rng.integers(3, 25))).tolist())
    arr = np.asarray([t for p in parts for t in p], dtype=np.uint16)
    arr.tofile(path)
    return arr


@pytest.fixture()
def stream(tmp_path: Path) -> tuple[Path, np.ndarray]:
    p = tmp_path / "train.bin"
    return p, _write_stream(p)


def test_doc_ids_from_tokens() -> None:
    x = torch.tensor([5, 6, EOT, 7, 8, EOT, EOT, 1])
    assert doc_ids_from_tokens(x, EOT).tolist() == [0, 0, 1, 1, 1, 2, 3, 3]


def test_windows_are_packed_and_shifted(stream: tuple[Path, np.ndarray]) -> None:
    path, arr = stream
    t = 16
    ds = PackedTokenDataset(path, t, EOT)
    assert len(ds) == (len(arr) - 1) // t
    for i in range(len(ds)):
        x, y, d = ds[i]
        assert x.shape == y.shape == d.shape == (t,)
        assert x.dtype == torch.int64
        np.testing.assert_array_equal(x.numpy(), arr[i * t : i * t + t])
        np.testing.assert_array_equal(y.numpy(), arr[i * t + 1 : i * t + t + 1])
        # doc id increments exactly at each EOT
        assert torch.equal(d, torch.cumsum((x == EOT).long(), 0))
    # at least one window packs multiple documents
    assert any(int(ds[i][2].max()) >= 1 for i in range(len(ds)))


def test_batcher_deterministic_and_covers_epoch(stream: tuple[Path, np.ndarray]) -> None:
    path, _ = stream
    ds = PackedTokenDataset(path, 8, EOT)
    b1 = DeterministicBatcher(ds, batch_size=4, seed=7)
    b2 = DeterministicBatcher(ds, batch_size=4, seed=7)
    for k in [0, 3, 10, 0]:
        assert torch.equal(b1.get_batch(k).x, b2.get_batch(k).x)  # resumable: batch k fixed
    n = len(ds)
    seen = [i for k in range(n // 4) for i in b1.indices(k)]
    assert len(set(seen)) == len(seen)  # no repeats within an epoch
    b3 = DeterministicBatcher(ds, batch_size=4, seed=8)
    assert b1.indices(0) != b3.indices(0) or b1.indices(1) != b3.indices(1)


def test_val_batcher_is_sequential(stream: tuple[Path, np.ndarray]) -> None:
    path, _ = stream
    ds = PackedTokenDataset(path, 8, EOT)
    b = DeterministicBatcher(ds, batch_size=3, shuffle=False)
    assert b.indices(0) == [0, 1, 2] and b.indices(1) == [3, 4, 5]


def test_build_batchers(tmp_path: Path) -> None:
    _write_stream(tmp_path / "train.bin", seed=1)
    _write_stream(tmp_path / "val.bin", n_docs=10, seed=2)
    (tmp_path / "meta.json").write_text(json.dumps({"eot_id": EOT, "vocab_size": 100}))
    train, val, meta = build_batchers(tmp_path, block_size=8, batch_size=2, seed=0)
    batch = train.get_batch(0)
    assert batch.x.shape == (2, 8) and batch.doc_ids.shape == (2, 8)
    assert meta["eot_id"] == EOT
    assert val.get_batch(0).y.shape == (2, 8)
    # val windows are a fixed random sample, identical regardless of the training seed
    _, val2, _ = build_batchers(tmp_path, block_size=8, batch_size=2, seed=123)
    assert val.indices(0) == val2.indices(0)
    assert val.indices(0) + val.indices(1) != [0, 1, 2, 3]
