"""FAISS vector index."""
from __future__ import annotations

import sys
from typing import List, Optional

import numpy as np

from .base import BaseVectorDB, QueryResult


class FaissVectorDB(BaseVectorDB):
    def __init__(self, dimension: int):
        import faiss
        self._dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._ids: List[str] = []

    @property
    def name(self) -> str:
        return "FAISS"

    def index(self, vectors: List[List[float]], ids: Optional[List[str]] = None) -> None:
        if not vectors:
            return
        arr = np.array(vectors, dtype=np.float32)
        self._index.add(arr)
        self._ids.extend(ids or [str(i) for i in range(len(self._ids), len(self._ids) + len(vectors))])

    def query(self, vector: List[float], k: int = 5) -> List[QueryResult]:
        if self._index.ntotal == 0:
            return []
        q = np.array([vector], dtype=np.float32)
        scores, indices = self._index.search(q, min(k, self._index.ntotal))
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append(QueryResult(index=int(idx), score=float(score)))
        return results

    def memory_bytes(self) -> int:
        return int(self._index.ntotal * self._dimension * 4)

    def close(self) -> None:
        pass
