"""Tokenizer-independent evaluation: bits per character (BPC) on the full cleaned validation split.

Per-token loss cannot compare models with different tokenizers (a model whose tokens cover more
characters looks "worse" per token). BPC normalizes by characters instead: every model re-encodes
the same validation stories with its own tokenizer, the total negative log-likelihood (including
predicting each end-of-story token) is summed, and divided by (characters + stories) · ln 2.

    python -m src.eval.bpc --ckpt checkpoints/best.pt checkpoints/v1/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.inference.generate import load_for_inference
from src.tokenizer.bpe import BPETokenizer
from src.training.train import amp_context


def validation_stories(data_dir: str = "data/tinystories") -> list[str]:
    """Decode the val shard back into stories (the BPE round-trip is exact)."""
    tok = BPETokenizer.load(Path(data_dir) / "tokenizer.json")
    ids = np.memmap(Path(data_dir) / "val.bin", dtype=np.uint16, mode="r")
    cuts = np.flatnonzero(ids == tok.eot_id).tolist() + [len(ids)]
    return [tok.decode(ids[a + 1 : b].tolist()) for a, b in zip(cuts[:-1], cuts[1:])]


@torch.no_grad()
def bits_per_char(ckpt_path: str, stories: list[str], device: str, batch_size: int = 16) -> dict[str, Any]:
    model, tok, ckpt = load_for_inference(ckpt_path, device)
    block = model.cfg.block_size
    stream: list[int] = []
    for s in stories:
        stream.append(tok.eot_id)
        stream.extend(tok.encode(s))
    stream.append(tok.eot_id)  # final end-of-story target
    data = torch.tensor(stream, dtype=torch.long)
    n_full = (len(data) - 1) // block  # windows with a full block of targets
    ctx = amp_context(torch.device(device), "bf16")
    total_nll, n_targets = 0.0, 0

    def score(chunks: list[torch.Tensor]) -> None:
        nonlocal total_nll, n_targets
        x = torch.stack([c[:-1] for c in chunks]).to(device)  # [B, T]
        y = torch.stack([c[1:] for c in chunks]).to(device)
        doc = torch.cumsum((x == tok.eot_id).long(), dim=1)
        with ctx:
            logits = model(x, doc_ids=doc).logits.float()
        total_nll += float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), reduction="sum"))
        n_targets += y.numel()

    for w0 in range(0, n_full, batch_size):
        score([data[w * block : w * block + block + 1] for w in range(w0, min(w0 + batch_size, n_full))])
    tail = data[n_full * block :]
    if len(tail) > 1:  # final partial window
        score([tail])
    assert n_targets == len(data) - 1, (n_targets, len(data))
    n_chars = sum(len(s) for s in stories) + len(stories)  # + one "end" symbol per story
    return {
        "checkpoint": ckpt_path,
        "context": block,
        "params": model.num_params(),
        "tokens": n_targets,
        "chars": n_chars,
        "chars_per_token": n_chars / n_targets,
        "nats_per_token": total_nll / n_targets,
        "bits_per_char": total_nll / math.log(2) / n_chars,
        "train_step": ckpt.get("step"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", default=["checkpoints/best.pt"])
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--out", default="runs/main/bpc.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stories = validation_stories(args.data_dir)
    print(f"{len(stories)} validation stories, {sum(map(len, stories)):,} characters")
    results = []
    for c in args.ckpt:
        r = bits_per_char(c, stories, device)
        results.append(r)
        print(f"{c}: {r['bits_per_char']:.4f} bits/char | {r['nats_per_token']:.4f} nats/token | "
              f"{r['chars_per_token']:.2f} chars/token | context {r['context']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"n_stories": len(stories), "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
