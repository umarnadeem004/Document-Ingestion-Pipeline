"""Common vector database interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class VectorDBInfo:
    name: str
    available: bool
    skip_reason: Optional[str] = None


@dataclass
class QueryResult:
    index: int
    score: float


class BaseVectorDB(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def index(self, vectors: List[List[float]], ids: Optional[List[str]] = None) -> None:
        ...

    @abstractmethod
    def query(self, vector: List[float], k: int = 5) -> List[QueryResult]:
        ...

    @abstractmethod
    def memory_bytes(self) -> int:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    def info(self) -> VectorDBInfo:
        return VectorDBInfo(name=self.name, available=True)
