"""Download a TinyStories subset, clean it, train the BPE tokenizer, write uint16 shards.

Usage:
    python -m src.data.prepare                      # defaults sized for a 4 GB laptop GPU
    python -m src.data.prepare --n_train 50000      # smaller/faster

Outputs in ``--out`` (default ``data/tinystories``):
    tokenizer.json  train.bin  val.bin  meta.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from itertools import islice
from pathlib import Path
from typing import Iterator

import numpy as np

from src.data.clean import clean_text
from src.tokenizer.bpe import BPETokenizer

DATASET = "roneneldan/TinyStories"

_worker_tok: BPETokenizer | None = None


def stream_stories(split: str, n: int, stats: dict[str, int] | None = None) -> list[str]:
    """Stream the first ``n`` non-empty stories of ``split`` (downloads only what is read).

    Each story goes through :func:`clean_text` (mojibake repair + punctuation normalization).
    """
    from datasets import load_dataset  # raw text download only; no `transformers` involved

    ds = load_dataset(DATASET, split=split, streaming=True)
    out: list[str] = []
    n_changed = 0
    for row in ds:
        raw = str(row["text"]).strip()
        text = clean_text(raw)
        if text:
            n_changed += text != raw
            out.append(text)
            if len(out) >= n:
                break
    if stats is not None:
        stats[split] = n_changed
    return out


def _init_worker(tok_path: str) -> None:
    global _worker_tok
    _worker_tok = BPETokenizer.load(tok_path)


def _encode_docs(docs: list[str]) -> np.ndarray:
    assert _worker_tok is not None
    eot = _worker_tok.eot_id
    ids: list[int] = []
    for d in docs:
        ids.append(eot)  # EOT prefixes every document (acts as BOS + boundary marker)
        ids.extend(_worker_tok.encode_ordinary(d))
    return np.asarray(ids, dtype=np.uint16)


def _batches(docs: list[str], size: int) -> Iterator[list[str]]:
    it = iter(docs)
    while batch := list(islice(it, size)):
        yield batch


def encode_to_bin(docs: list[str], tok_path: Path, out_path: Path, workers: int) -> int:
    n_tokens = 0
    with open(out_path, "wb") as f, mp.Pool(workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        for arr in pool.imap(_encode_docs, _batches(docs, 1000), chunksize=1):  # imap keeps order
            arr.tofile(f)
            n_tokens += len(arr)
    return n_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--n_train", type=int, default=1_000_000, help="training stories to download")
    ap.add_argument("--n_val", type=int, default=100_000, help="validation stories (the split has ~22k)")
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--tok_train_docs", type=int, default=100_000, help="stories used to learn merges")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[1/4] streaming {args.n_train} train + {args.n_val} val stories from {DATASET} ...")
    changed: dict[str, int] = {}
    train_docs = stream_stories("train", args.n_train, changed)
    val_docs = stream_stories("validation", args.n_val, changed)
    print(f"      got {len(train_docs)} train / {len(val_docs)} val stories ({time.time() - t0:.0f}s)")

    print(f"[2/4] training byte-level BPE (vocab {args.vocab_size}) on {args.tok_train_docs} stories ...")
    t1 = time.time()
    tok = BPETokenizer.train(train_docs[: args.tok_train_docs], args.vocab_size, verbose=True)
    tok_path = out / "tokenizer.json"
    tok.save(tok_path)
    print(f"      vocab_size={tok.vocab_size} eot_id={tok.eot_id} ({time.time() - t1:.0f}s)")

    print(f"[3/4] encoding with {args.workers} workers ...")
    t2 = time.time()
    n_train = encode_to_bin(train_docs, tok_path, out / "train.bin", args.workers)
    n_val = encode_to_bin(val_docs, tok_path, out / "val.bin", args.workers)
    train_chars = sum(len(d) for d in train_docs)
    print(f"      train={n_train:,} tokens, val={n_val:,} tokens ({time.time() - t2:.0f}s)")

    meta = {
        "dataset": DATASET,
        "vocab_size": tok.vocab_size,
        "eot_id": tok.eot_id,
        "dtype": "uint16",
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": n_train,
        "val_tokens": n_val,
        "chars_per_token": round(train_chars / max(1, n_train - len(train_docs)), 3),
        "tokenizer_train_docs": min(args.tok_train_docs, len(train_docs)),
        "cleaned_train_docs_changed": changed.get("train", 0),
        "cleaned_val_docs_changed": changed.get("validation", 0),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[4/4] wrote {out}/(tokenizer.json, train.bin, val.bin, meta.json) in {time.time() - t0:.0f}s")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
