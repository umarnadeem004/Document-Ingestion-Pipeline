"""Shared data structures used across all chunking strategies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class Chunk:
    chunk_id: str
    text: str
    method: str
    word_count: int
    char_count: int
    start_word: Optional[int] = None
    end_word: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "method": self.method,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "start_word": self.start_word,
            "end_word": self.end_word,
            "metadata": self.metadata,
        }
