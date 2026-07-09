"""Chroma in-memory vector index."""
from __future__ import annotations

from typing import List, Optional

from .base import BaseVectorDB, QueryResult


class ChromaVectorDB(BaseVectorDB):
    def __init__(self, dimension: int):
        import chromadb
        self._dimension = dimension
        self._client = chromadb.Client()
        self._collection = self._client.create_collection(
            name="ingest_benchmark",
            metadata={"hnsw:space": "cosine"},
        )
        self._count = 0

    @property
    def name(self) -> str:
        return "Chroma"

    def index(self, vectors: List[List[float]], ids: Optional[List[str]] = None) -> None:
        if not vectors:
            return
        start = self._count
        id_list = ids or [str(start + i) for i in range(len(vectors))]
        self._collection.add(
            embeddings=vectors,
            ids=id_list,
            documents=[""] * len(vectors),
        )
        self._count += len(vectors)

    def query(self, vector: List[float], k: int = 5) -> List[QueryResult]:
        if self._count == 0:
            return []
        result = self._collection.query(query_embeddings=[vector], n_results=min(k, self._count))
        id_list = result["ids"][0]
        distances = result["distances"][0]
        results = []
        for doc_id, dist in zip(id_list, distances):
            idx = int(doc_id)
            score = 1.0 - float(dist)
            results.append(QueryResult(index=idx, score=score))
        return results

    def memory_bytes(self) -> int:
        return self._count * self._dimension * 4

    def close(self) -> None:
        try:
            self._client.delete_collection("ingest_benchmark")
        except Exception:
            pass
