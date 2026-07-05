"""
Recursive Chunking Strategy.

Splits text hierarchically: first by paragraphs (double newline), then by
sentences within a paragraph, greedily packing sentences into a chunk until
a target word-count budget is reached. This preserves sentence and
paragraph boundaries, avoiding the mid-sentence cuts that fixed-size
chunking produces, and yields better local context preservation.

Sentence splitting is language-aware: NLTK's Punkt tokenizer (tuned for
English/Latin-script abbreviation handling) is used by default, but text
containing Arabic-script sentence terminators - the Urdu full stop "۔" or
the Arabic question mark "؟", which Punkt does not recognize - is instead
split with a Unicode-aware regex that covers Latin, Arabic, and Urdu
sentence-ending punctuation. This keeps chunking correct for English,
Arabic, and Urdu documents (and mixed-language documents) without needing
per-language NLP models.
"""
from __future__ import annotations

import re
from typing import List

import nltk

from .base import Chunk

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# Sentence-ending punctuation across supported scripts:
# . ! ? (Latin/English)  ۔ (Urdu full stop)  ؟ (Arabic question mark)
_SENTENCE_END_CHARS = r".!?۔؟"
_MULTILINGUAL_SPLIT_RE = re.compile(rf"(?<=[{_SENTENCE_END_CHARS}])\s+")
_ARABIC_SCRIPT_TERMINATOR_RE = re.compile(r"[۔؟]")


def _split_into_paragraphs(text: str) -> List[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def _split_into_sentences(paragraph: str) -> List[str]:
    # Arabic-script sentence terminators (Urdu ۔ / Arabic ؟) are not
    # recognized by NLTK's English-trained Punkt model, which would
    # otherwise treat the whole paragraph as a single "sentence". Detect
    # their presence and use the multilingual regex splitter instead.
    if _ARABIC_SCRIPT_TERMINATOR_RE.search(paragraph):
        return [s.strip() for s in _MULTILINGUAL_SPLIT_RE.split(paragraph) if s.strip()]

    try:
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(paragraph)
    except Exception:
        return [s.strip() for s in _MULTILINGUAL_SPLIT_RE.split(paragraph) if s.strip()]


def chunk_recursive(
    text: str,
    target_chunk_size_words: int = 200,
    max_chunk_size_words: int = 300,
    overlap_sentences: int = 1,
) -> List[Chunk]:
    if not text or not text.strip():
        return []

    paragraphs = _split_into_paragraphs(text)

    # Flatten to a stream of sentences so we can pack across paragraph
    # boundaries when a paragraph alone is too small, while preferring to
    # keep whole paragraphs together where the size budget allows.
    all_sentences: List[str] = []
    for para in paragraphs:
        for sent in _split_into_sentences(para):
            if sent.strip():
                all_sentences.append(sent.strip())

    if not all_sentences:
        return []

    sentence_word_counts = [len(s.split()) for s in all_sentences]
    n = len(all_sentences)

    chunks: List[Chunk] = []
    word_offset = 0
    chunk_index = 0
    i = 0  # index of the first sentence in the current window

    while i < n:
        j = i
        wc = 0
        # Greedily add sentences until we hit the target size (soft cap),
        # never exceeding the max size (hard cap) unless a single sentence
        # alone already exceeds it (then that one sentence becomes its own chunk).
        while j < n:
            next_wc = wc + sentence_word_counts[j]
            if next_wc > max_chunk_size_words and j > i:
                break
            wc = next_wc
            j += 1
            if wc >= target_chunk_size_words:
                break

        chunk_sentences = all_sentences[i:j]
        chunk_text = " ".join(chunk_sentences)
        actual_wc = len(chunk_text.split())

        chunks.append(Chunk(
            chunk_id=f"recursive-{chunk_index}",
            text=chunk_text,
            method="recursive",
            start_word=word_offset,
            end_word=word_offset + actual_wc,
            word_count=actual_wc,
            char_count=len(chunk_text),
            metadata={"sentence_count": len(chunk_sentences)},
        ))
        chunk_index += 1
        word_offset += actual_wc

        if j >= n:
            break

        # Advance the window start, backing up by `overlap_sentences` for
        # context continuity, but always making forward progress (next_i is
        # guaranteed to be > i since j > i and overlap never backs up past i+1).
        i = max(i + 1, j - overlap_sentences)

    return chunks
