from __future__ import annotations

import pytest

from src.data.clean import clean_text, repair_mojibake


def _mojibake(s: str) -> str:
    """Simulate the upstream bug: UTF-8 bytes decoded as cp1252 (undefined bytes dropped)."""
    return s.encode("utf-8").decode("cp1252", errors="ignore")


@pytest.mark.parametrize(
    "original",
    [
        "\u201cBe careful!\u201d she said.",
        "daddy\u2019s tie",
        "\u2018hi\u2019 and \u201chello\u201d",
        "wait \u2013 no \u2014 yes\u2026",
        "caf\u00e9 na\u00efve",
    ],
)
def test_repair_roundtrip(original: str) -> None:
    broken = _mojibake(original)
    assert broken != original
    assert repair_mojibake(broken) == original


def test_real_tinystories_snippets() -> None:
    assert clean_text("friendly \u00e2\u20ac\u0153hi\u00e2\u20ac and \u00e2\u20ac\u0153hello\u00e2\u20ac.") == (
        'friendly "hi" and "hello".'
    )
    assert clean_text("She took her daddy\u00e2\u20ac\u2122s tie.") == "She took her daddy's tie."
    assert clean_text("touch it!\u00e2\u20ac Annie") == 'touch it!" Annie'


def test_normalizes_punctuation_and_spaces() -> None:
    assert clean_text("  \u201cA\u201d\u00a0\u2014  b\u2026 ") == '"A" - b...'


def test_plain_ascii_unchanged() -> None:
    s = 'Once upon a time, Tom said, "Let\'s play!"\n\nThe end.'
    assert clean_text(s) == s


def test_no_mojibake_left() -> None:
    s = clean_text(_mojibake("\u201cOne\u201d \u2018two\u2019 three\u2026 caf\u00e9"))
    assert "\u00e2" not in s and "\u20ac" not in s and "\u00c3" not in s
    assert s == "\"One\" 'two' three... caf\u00e9"
