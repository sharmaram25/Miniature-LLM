"""Deterministic memory-mapped token loader with sequence packing and document-ID tracking.

On-disk format (written by :mod:`src.data.prepare`): a flat ``uint16`` stream where every
document is *prefixed* with ``<|endoftext|>`` (EOT). Documents are packed back to back, so a
training window of ``block_size + 1`` tokens generally spans several documents. Document IDs
are recovered on the fly as ``cumsum(x == EOT)`` inside each window, which lets the model mask
attention across document boundaries without storing an extra file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Batch:
    x: torch.Tensor  # [B, T] input ids (int64)
    y: torch.Tensor  # [B, T] next-token targets (int64)
    doc_ids: torch.Tensor  # [B, T] document index within each window (int64)

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "Batch":
        return Batch(
            self.x.to(device, non_blocking=non_blocking),
            self.y.to(device, non_blocking=non_blocking),
            self.doc_ids.to(device, non_blocking=non_blocking),
        )


def load_meta(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8"))


def doc_ids_from_tokens(x: torch.Tensor, eot_id: int) -> torch.Tensor:
    """``x: [..., T] -> [..., T]``: each EOT starts a new document (EOT belongs to the new doc)."""
    return torch.cumsum((x == eot_id).long(), dim=-1)


class PackedTokenDataset(Dataset):
    """Non-overlapping packed windows over a ``uint16`` memmap.

    Window ``i`` covers tokens ``[i*T, i*T + T + 1)``; ``x`` is the first ``T`` tokens and
    ``y`` the same window shifted by one. Returns ``(x, y, doc_ids)`` each ``[T]``.
    """

    def __init__(self, path: str | Path, block_size: int, eot_id: int) -> None:
        self.path = Path(path)
        self.block_size = block_size
        self.eot_id = eot_id
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n_windows = (len(self.tokens) - 1) // block_size
        if self.n_windows <= 0:
            raise ValueError(f"{path} has too few tokens ({len(self.tokens)}) for block_size {block_size}")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0 <= i < self.n_windows:
            raise IndexError(i)
        start = i * self.block_size
        chunk = torch.from_numpy(self.tokens[start : start + self.block_size + 1].astype(np.int64))
        x, y = chunk[:-1], chunk[1:]
        return x, y, doc_ids_from_tokens(x, self.eot_id)


class DeterministicBatcher:
    """Stateless, resumable batch provider.

    Batch ``k`` is fully determined by ``(seed, k)``: windows are visited in a per-epoch
    permutation drawn from ``torch.Generator().manual_seed(seed + epoch)``. Resuming at step
    ``k`` therefore reproduces exactly the same data order (fixed data order for ablations).
    """

    def __init__(
        self,
        dataset: PackedTokenDataset,
        batch_size: int,
        seed: int = 1337,
        shuffle: bool = True,
        pin_memory: bool = False,
    ) -> None:
        self.ds = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self._perm_epoch = -1
        self._perm: torch.Tensor | None = None

    def _order(self, epoch: int) -> torch.Tensor:
        if self._perm_epoch != epoch:
            n = len(self.ds)
            if self.shuffle:
                g = torch.Generator().manual_seed(self.seed + epoch)
                self._perm = torch.randperm(n, generator=g)
            else:
                self._perm = torch.arange(n)
            self._perm_epoch = epoch
        assert self._perm is not None
        return self._perm

    def indices(self, k: int) -> list[int]:
        n = len(self.ds)
        out: list[int] = []
        for j in range(k * self.batch_size, (k + 1) * self.batch_size):
            epoch, pos = divmod(j, n)
            out.append(int(self._order(epoch)[pos]))
        return out

    def get_batch(self, k: int) -> Batch:
        items = [self.ds[i] for i in self.indices(k)]
        x = torch.stack([it[0] for it in items])
        y = torch.stack([it[1] for it in items])
        d = torch.stack([it[2] for it in items])
        if self.pin_memory:
            x, y, d = x.pin_memory(), y.pin_memory(), d.pin_memory()
        return Batch(x, y, d)

    def epoch_of(self, k: int) -> float:
        return k * self.batch_size / len(self.ds)


VAL_SEED = 0  # independent of the training seed: every run is scored on the same val windows


def build_batchers(
    data_dir: str | Path,
    block_size: int,
    batch_size: int,
    seed: int,
    pin_memory: bool = False,
) -> tuple[DeterministicBatcher, DeterministicBatcher, dict]:
    """Train batcher (shuffled by ``seed``) and val batcher for a prepared data dir.

    The val batcher draws windows in a *fixed* random order (``VAL_SEED``) so that the first
    ``eval_iters`` batches are a representative sample spread over the whole split. (Taking
    the first windows sequentially is biased: the opening stories of TinyStories-valid are
    easier and scored ~0.17 nats lower than the split average.)
    """
    meta = load_meta(data_dir)
    eot = int(meta["eot_id"])
    train = PackedTokenDataset(Path(data_dir) / "train.bin", block_size, eot)
    val = PackedTokenDataset(Path(data_dir) / "val.bin", block_size, eot)
    return (
        DeterministicBatcher(train, batch_size, seed, shuffle=True, pin_memory=pin_memory),
        DeterministicBatcher(val, batch_size, VAL_SEED, shuffle=True, pin_memory=pin_memory),
        meta,
    )
