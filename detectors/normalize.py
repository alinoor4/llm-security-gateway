"""Normalized text views for obfuscation-resistant injection detection."""

from __future__ import annotations

import re
import unicodedata

# Cyrillic / Greek letters that render like Latin ones.
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "у": "y", "х": "x", "і": "i", "ѕ": "s", "ј": "j",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "І": "I",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "ρ": "p",
    "Ο": "O", "Α": "A", "Ε": "E", "Ι": "I",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s"})
# "i g n o r e" / "i-g-n-o-r-e" / "i.g.n.o.r.e" -> "ignore"
_SPLIT_LETTERS = re.compile(r"(?<=\b\w)[-_.\s](?=\w\b)")
_INTRA_WORD_HYPHEN = re.compile(r"(?<=\w)-(?=\w)")


def normalized_views(text: str) -> list[str]:
    """Return de-obfuscated variants of `text` (the original is not included)."""
    base = unicodedata.normalize("NFKC", text)
    base = "".join(ch for ch in base if unicodedata.category(ch) != "Cf")  # zero-width etc.
    base = base.translate(_HOMOGLYPHS)
    return [
        base,
        base.translate(_LEET),
        _SPLIT_LETTERS.sub("", base),
        _INTRA_WORD_HYPHEN.sub("", base),
    ]
