"""
Text cleaning / preprocessing module.

Normalizes whitespace, removes control/special characters, fixes common
OCR/PDF extraction artifacts (hyphenated line-wraps, repeated punctuation),
and collapses excessive blank lines while preserving paragraph structure.
"""
from __future__ import annotations

import re
import unicodedata

# Characters we consider safe to keep (letters, numbers, common punctuation,
# whitespace, and most unicode letters for multilingual support)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")
_REPEATED_PUNCT_RE = re.compile(r"([!?.,;:]){3,}")
_BULLET_NORMALIZE_RE = re.compile(r"^[\u2022\u25cf\u25aa\-\*]\s*", re.MULTILINE)
_NON_PRINTABLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)

    # Remove zero-width / invisible characters
    text = _NON_PRINTABLE_RE.sub("", text)

    # Remove control characters
    text = _CONTROL_CHARS_RE.sub("", text)

    # Fix hyphenated words broken across lines (e.g. "informa-\ntion" -> "information")
    text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)

    # Normalize bullets to a consistent dash
    text = _BULLET_NORMALIZE_RE.sub("- ", text)

    # Collapse repeated punctuation (e.g. "!!!!" -> "!")
    text = _REPEATED_PUNCT_RE.sub(r"\1", text)

    # Collapse multiple spaces/tabs
    text = _MULTI_SPACE_RE.sub(" ", text)

    # Collapse excessive blank lines to a max of one blank line
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)

    # Strip trailing whitespace on each line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def compute_word_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def compute_char_count(text: str) -> int:
    return len(text or "")


def compute_sentence_count(text: str) -> int:
    if not text:
        return 0
    # Sentence boundary heuristic covering Latin (.!?) as well as Arabic-script
    # terminators: Urdu full stop "۔" and Arabic question mark "؟".
    sentences = re.split(r"(?<=[.!?۔؟])\s+", text.strip())
    return len([s for s in sentences if s.strip()])
