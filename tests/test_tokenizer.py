from __future__ import annotations

from pathlib import Path

import pytest

from src.tokenizer.bpe import EOT, BPETokenizer

CORPUS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside.",
    "One day, Tom saw a big red ball! He said, \"Can I play with it?\" His mom smiled.",
    "The cat's hat was blue; the dog's hat wasn't. They'll share 3 apples and 42 pears.",
] * 20

EDGE_CASES = [
    "",
    " ",
    "   leading and trailing   ",
    "a",
    "Hello, world!",
    "ASCII punctuation: !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "tabs\tand\nnewlines\r\n\n  mixed  \t",
    "numbers 0 1 12 123 1234 12345 3.14159 -7",
    "don't can't I'm we've they're you'll he'd",
    "snake_case __dunder__ CamelCase ALLCAPS",
    "unicode: café naïve 東京 😀 👩‍👩‍👧 Привет",
    "repeated " * 50,
    "<|endoftext|> appears as plain text",
]


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(CORPUS, vocab_size=256 + 100 + 1)


def test_vocab_layout(tok: BPETokenizer) -> None:
    assert tok.vocab_size == 357
    assert tok.eot_id == 356
    assert len(tok.merges) == 100
    assert max(tok.vocab) == 355


@pytest.mark.parametrize("text", EDGE_CASES + CORPUS[:3])
def test_roundtrip_exact(tok: BPETokenizer, text: str) -> None:
    ids = tok.encode(text)
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == text


def test_compression(tok: BPETokenizer) -> None:
    text = CORPUS[0]
    assert len(tok.encode(text)) < 0.5 * len(text.encode("utf-8"))


def test_special_tokens(tok: BPETokenizer) -> None:
    text = f"first story{EOT}second story"
    ids = tok.encode(text, allow_special=True)
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == text
    assert tok.eot_id not in tok.encode(text)  # ordinary encoding never emits specials


def test_training_deterministic() -> None:
    a = BPETokenizer.train(CORPUS, vocab_size=300)
    b = BPETokenizer.train(CORPUS, vocab_size=300)
    assert a.merges == b.merges


def test_first_merge_is_most_frequent_pair() -> None:
    t = BPETokenizer.train(["ab ab ab cd"], vocab_size=258, special_tokens=[])
    assert t.merges[0] == (ord("a"), ord("b"))


def test_save_load(tok: BPETokenizer, tmp_path: Path) -> None:
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    assert tok2.merges == tok.merges
    assert tok2.special_tokens == tok.special_tokens
    for text in EDGE_CASES:
        assert tok2.encode(text) == tok.encode(text)
