"""Common embedding model interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EmbeddingModelInfo:
    name: str
    dimension: int
    available: bool
    skip_reason: Optional[str] = None


class BaseEmbedder(ABC):
    """Wraps an embedding model behind embed(list[str]) -> list[list[float]]."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...

    @abstractmethod
    def embed(self, texts: List[str], *, is_query: bool = False) -> List[List[float]]:
        ...

    def info(self) -> EmbeddingModelInfo:
        return EmbeddingModelInfo(name=self.name, dimension=self.dimension, available=True)
