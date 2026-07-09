"""Milvus Lite (embedded) vector index — skips gracefully if unavailable."""
from __future__ import annotations

import os
from typing import List, Optional

from .base import BaseVectorDB, QueryResult, VectorDBInfo

# Keep the Milvus Lite file next to the benchmark module so runs from any cwd
# reuse the same local store and it stays out of the repo root.
_DEFAULT_MILVUS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmark",
    "milvus_benchmark.db",
)


class MilvusVectorDB(BaseVectorDB):
    def __init__(self, dimension: int, db_path: Optional[str] = None):
        self._dimension = dimension
        db_path = db_path or _DEFAULT_MILVUS_PATH
        self._db_path = db_path
        self._available = False
        self._skip_reason: Optional[str] = None
        self._client = None
        self._collection_name = "ingest_chunks"
        self._count = 0

        try:
            from pymilvus import MilvusClient
            self._client = MilvusClient(uri=db_path)
            if self._client.has_collection(self._collection_name):
                self._client.drop_collection(self._collection_name)
            self._client.create_collection(
                collection_name=self._collection_name,
                dimension=dimension,
                metric_type="IP",
            )
            self._available = True
        except Exception as e:
            self._skip_reason = f"Milvus unavailable: {e}"

    @property
    def name(self) -> str:
        return "Milvus"

    def info(self) -> VectorDBInfo:
        if self._available:
            return VectorDBInfo(name=self.name, available=True)
        return VectorDBInfo(name=self.name, available=False, skip_reason=self._skip_reason)

    def index(self, vectors: List[List[float]], ids: Optional[List[str]] = None) -> None:
        if not self._available or not vectors:
            return
        if ids:
            id_list = [int(i) for i in ids]
        else:
            id_list = [self._count + i for i in range(len(vectors))]
        data = [{"id": id_list[i], "vector": vectors[i]} for i in range(len(vectors))]
        self._client.insert(collection_name=self._collection_name, data=data)
        self._count += len(vectors)

    def query(self, vector: List[float], k: int = 5) -> List[QueryResult]:
        if not self._available or self._count == 0:
            return []
        results = self._client.search(
            collection_name=self._collection_name,
            data=[vector],
            limit=min(k, self._count),
            output_fields=["id"],
        )
        out = []
        for hit in results[0]:
            idx = int(hit["id"])
            out.append(QueryResult(index=idx, score=float(hit["distance"])))
        return out

    def memory_bytes(self) -> int:
        return self._count * self._dimension * 4

    def close(self) -> None:
        if self._client and self._available:
            try:
                if self._client.has_collection(self._collection_name):
                    self._client.drop_collection(self._collection_name)
            except Exception:
                pass
