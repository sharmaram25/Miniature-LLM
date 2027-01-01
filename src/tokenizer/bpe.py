"""Trainable byte-level BPE tokenizer (from scratch, no external tokenizer libraries).

Vocabulary layout: ids ``0..255`` are raw bytes, ``256..256+n_merges-1`` are merges in rank
order, and special tokens (``<|endoftext|>``) come last. Text is first split into chunks by
a GPT-2-style regex so merges never cross word/whitespace/punctuation boundaries; BPE then
runs inside each chunk. Because every id maps to a byte string, ``decode(encode(s)) == s``
for any valid Unicode string.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

# Contractions | letters | 1-3 digits | underscores | other symbols | trailing spaces | spaces.
# Every character matches some alternative, so chunks always concatenate back to the input.
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?_+| ?[^\s\w]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"

Pair = tuple[int, int]


def _pairs(ids: list[int]) -> list[Pair]:
    return list(zip(ids, ids[1:]))


def _merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    out: list[int] = []
    i, n = 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level BPE with ``train``, ``encode``, ``decode``, ``save``, ``load``."""

    def __init__(
        self,
        merges: list[Pair] | None = None,
        special_tokens: list[str] | None = None,
        pattern: str = SPLIT_PATTERN,
    ) -> None:
        self.pattern = pattern
        self._re = re.compile(pattern)
        self.merges: list[Pair] = list(merges or [])
        self.ranks: dict[Pair, int] = {p: 256 + i for i, p in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for p, idx in self.ranks.items():
            self.vocab[idx] = self.vocab[p[0]] + self.vocab[p[1]]
        self.special_tokens: dict[str, int] = {}
        for tok in special_tokens if special_tokens is not None else [EOT]:
            self.special_tokens[tok] = 256 + len(self.merges) + len(self.special_tokens)
        self.inverse_special: dict[int, str] = {v: k for k, v in self.special_tokens.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    # ------------------------------------------------------------------ training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: list[str] | None = None,
        pattern: str = SPLIT_PATTERN,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Learn ``vocab_size - 256 - len(special_tokens)`` merges from ``texts``.

        Works on unique regex chunks weighted by frequency, with an inverted index
        (pair -> chunks) and a lazy max-heap, so each merge only touches affected chunks.
        Ties are broken by the smaller pair, so training is fully deterministic.
        """
        specials = special_tokens if special_tokens is not None else [EOT]
        n_merges = vocab_size - 256 - len(specials)
        if n_merges < 0:
            raise ValueError("vocab_size too small for byte alphabet + special tokens")
        split_re = re.compile(pattern)

        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(split_re.findall(text))
        words: list[list[int]] = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs: list[int] = list(chunk_counts.values())

        pair_counts: dict[Pair, int] = defaultdict(int)
        where: dict[Pair, set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in _pairs(w):
                pair_counts[p] += f
                where[p].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[Pair] = []
        while len(merges) < n_merges and heap:
            neg, best = heapq.heappop(heap)
            if pair_counts.get(best, 0) != -neg or -neg <= 0:
                continue  # stale heap entry
            new_id = 256 + len(merges)
            merges.append(best)
            changed: set[Pair] = set()
            for wi in list(where[best]):
                w = words[wi]
                if len(w) < 2:
                    continue
                old = _pairs(w)
                if best not in old:
                    continue
                f = freqs[wi]
                new_w = _merge(w, best, new_id)
                for p in old:
                    pair_counts[p] -= f
                    changed.add(p)
                for p in _pairs(new_w):
                    pair_counts[p] += f
                    where[p].add(wi)
                    changed.add(p)
                words[wi] = new_w
            del where[best]
            pair_counts.pop(best, None)
            changed.discard(best)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)
            if verbose and len(merges) % 500 == 0:
                print(f"  merges: {len(merges)}/{n_merges}")
        return cls(merges, specials, pattern)

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best = min(_pairs(ids), key=lambda p: self.ranks.get(p, 1 << 30))
            rank = self.ranks.get(best)
            if rank is None:
                break
            ids = _merge(ids, best, rank)
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._re.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode ``text``. If ``allow_special``, literal special-token strings map to their ids."""
        if not allow_special or self._special_re is None:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts: list[bytes] = []
        for i in ids:
            i = int(i)
            if i in self.inverse_special:
                parts.append(self.inverse_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.decode([i])

    # ------------------------------------------------------------------ persistence
    def to_json(self) -> str:
        return json.dumps(
            {
                "type": "byte_bpe",
                "version": 1,
                "pattern": self.pattern,
                "merges": [list(p) for p in self.merges],
                "special_tokens": list(self.special_tokens),
            }
        )

    @classmethod
    def from_json(cls, s: str) -> "BPETokenizer":
        data = json.loads(s)
        if data.get("type") != "byte_bpe":
            raise ValueError("not a byte_bpe tokenizer description")
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        return cls(merges, data["special_tokens"], data["pattern"])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
