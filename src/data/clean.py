"""Text cleaning for TinyStories.

About 5.6% of TinyStories stories contain *mojibake*: UTF-8 punctuation that was decoded as
cp1252 somewhere upstream, e.g. ``“`` (E2 80 9C) appears as ``â€œ`` and ``’`` as ``â€™``.
The closing quote ``”`` (E2 80 9D) usually appears as a bare ``â€`` because byte 0x9D has no
cp1252 character and was dropped.

:func:`clean_text` repairs these sequences and normalizes typographic punctuation to ASCII, so
the same quote is always the same token (the corpus is overwhelmingly ASCII-quoted already).
"""
from __future__ import annotations

import re
import unicodedata

# Longest sequences first: the bare "â€" (closing quote with 0x9D dropped) must come last.
_MOJIBAKE: list[tuple[str, str]] = [
    ("\u00e2\u20ac\u0153", "\u201c"),  # “
    ("\u00e2\u20ac\u009d", "\u201d"),  # ” (0x9D survived as a C1 control char)
    ("\u00e2\u20ac\u2122", "\u2019"),  # ’
    ("\u00e2\u20ac\u02dc", "\u2018"),  # ‘
    ("\u00e2\u20ac\u201c", "\u2013"),  # –
    ("\u00e2\u20ac\u201d", "\u2014"),  # —
    ("\u00e2\u20ac\u00a6", "\u2026"),  # …
    ("\u00e2\u20ac", "\u201d"),  # ” with 0x9D dropped
]
# Two-byte Latin-1 mojibake such as "Ã©" -> "é", "Â " -> nbsp.
_LATIN1_MOJIBAKE = re.compile("[\u00c2\u00c3][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013\u2014\u2018\u2019\u201a\u201c\u201d\u201e\u2020\u2021\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]")

_ASCII_PUNCT = str.maketrans(
    {
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
        "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u00a0": " ", "\u2009": " ", "\u202f": " ",
        "\u00ad": "", "\u200b": "", "\ufeff": "",
    }
)
_MULTISPACE = re.compile(r"[ \t]{2,}")


def _fix_latin1(m: re.Match[str]) -> str:
    try:
        return m.group(0).encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return m.group(0)


def repair_mojibake(text: str) -> str:
    """Undo cp1252-decoded UTF-8 punctuation and accented letters."""
    if "\u00e2\u20ac" in text:
        for bad, good in _MOJIBAKE:
            text = text.replace(bad, good)
    if "\u00c3" in text or "\u00c2" in text:
        text = _LATIN1_MOJIBAKE.sub(_fix_latin1, text)
    return text


def clean_text(text: str) -> str:
    """Repair mojibake, NFC-normalize, map typographic punctuation to ASCII, tidy spaces."""
    text = repair_mojibake(text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ASCII_PUNCT).replace("\u2026", "...")
    text = _MULTISPACE.sub(" ", text)
    return text.strip()
