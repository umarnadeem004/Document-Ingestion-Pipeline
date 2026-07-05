"""
Fixed-Size Chunking Strategy.

Splits text into chunks of a fixed number of words, with configurable
overlap between consecutive chunks to preserve some context across
chunk boundaries. Simplest and fastest strategy; ignores sentence/
paragraph boundaries entirely, so it can cut sentences mid-way.
"""
from __future__ import annotations

from typing import List

from .base import Chunk


def chunk_fixed_size(
    text: str,
    chunk_size_words: int = 200,
    overlap_words: int = 30,
) -> List[Chunk]:
    if not text or not text.strip():
        return []

    words = text.split()
    if overlap_words >= chunk_size_words:
        overlap_words = max(0, chunk_size_words // 4)

    chunks: List[Chunk] = []
    start = 0
    index = 0
    step = chunk_size_words - overlap_words

    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunks.append(Chunk(
            chunk_id=f"fixed-{index}",
            text=chunk_text,
            method="fixed_size",
            start_word=start,
            end_word=end,
            word_count=len(chunk_words),
            char_count=len(chunk_text),
            metadata={"overlap_words": overlap_words, "chunk_size_words": chunk_size_words},
        ))

        index += 1
        if end == len(words):
            break
        start += step

    return chunks
