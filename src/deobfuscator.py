"""Adversarial text normalization and de-obfuscation utilities.

Prevents evasion via zero-width characters, leetspeak inside words,
spoken number words ("four one one one"), or spaced digits ("4 1 1 1").
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u2060]")
_WHITESPACE_RE = re.compile(r"\s+")

_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_SPOKEN_DIGIT_RUN_RE = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    r"(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)){3,}\b"
)

_SPACED_DIGIT_RUN_RE = re.compile(r"(?<!\d)(?:\d\s+){3,}\d(?!\d)")

_LEET_MAP = str.maketrans({"@": "a", "$": "s", "!": "i"})
_INNER_LEET_WORD_RE = re.compile(
    r"\b(?:[a-z]+[@$!013457][a-z013457@$!]*|[@$!013457]+[a-z][a-z013457@$!]*)\b"
)
_INNER_DIGIT_TRANS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_HAS_DIGIT_RE = re.compile(r"\d")
_HAS_SPACED_DIGIT_RE = re.compile(r"\d \d")
_HAS_LEET_HINT_RE = re.compile(r"[@$!013457]")
_HAS_SPOKEN_HINT_RE = re.compile(r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b")


def clean_normalize(text: str) -> str:
    """Normalize Unicode, remove zero-width chars, and collapse whitespace without altering digits."""
    if not text:
        return ""
    if text.isascii():
        if "  " not in text and "\t" not in text and "\n" not in text:
            return text.strip().lower()
        return " ".join(text.split()).lower()
    decomposed = unicodedata.normalize("NFKC", text)
    stripped = _ZERO_WIDTH_RE.sub("", decomposed)
    return _WHITESPACE_RE.sub(" ", stripped).strip().lower()


def _replace_spoken_digits(match: re.Match[str]) -> str:
    tokens = match.group(0).split()
    return "".join(_SPOKEN_DIGITS[t] for t in tokens)


def _replace_spaced_digits(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


def _replace_inner_leet(match: re.Match[str]) -> str:
    return match.group(0).translate(_LEET_MAP).translate(_INNER_DIGIT_TRANS)


def adversarial_normalize_clean(cleaned: str) -> str:
    """De-obfuscate an already clean-normalized lowercase string."""
    if not cleaned:
        return ""
    step1 = _SPOKEN_DIGIT_RUN_RE.sub(_replace_spoken_digits, cleaned) if _HAS_SPOKEN_HINT_RE.search(cleaned) else cleaned
    step2 = _SPACED_DIGIT_RUN_RE.sub(_replace_spaced_digits, step1) if _HAS_SPACED_DIGIT_RE.search(step1) else step1
    if _HAS_LEET_HINT_RE.search(step2):
        return _INNER_LEET_WORD_RE.sub(_replace_inner_leet, step2)
    return step2


def adversarial_normalize(text: str) -> str:
    """Produce a de-obfuscated lowercase representation resilient to evasion attacks."""
    return adversarial_normalize_clean(clean_normalize(text))
