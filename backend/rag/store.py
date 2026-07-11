"""Persistent hybrid retrieval store (BM25 + FAISS)."""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import ChunkRecord

RAG_STORAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "storage", "rag")
CHUNKS_PATH = os.path.join(RAG_STORAGE_DIR, "chunks.json")
FAISS_PATH = os.path.join(RAG_STORAGE_DIR, "faiss.index")
META_PATH = os.path.join(RAG_STORAGE_DIR, "meta.json")

_lock = threading.Lock()
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRAGStore:
    """In-memory BM25 + FAISS index with JSON persistence."""

    def __init__(self):
        self._chunks: List[ChunkRecord] = []
        self._chunk_index: Dict[str, int] = {}
        self._bm25 = None
        self._tokenized_corpus: List[List[str]] = []
        self._faiss_index = None
        self._dimension: int = 0
        self._embedding_model: str = "BGE-Large"
        self._loaded = False

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def load(self) -> None:
        with _lock:
            if not os.path.exists(CHUNKS_PATH):
                self._chunks = []
                self._chunk_index = {}
                self._rebuild_bm25()
                self._loaded = True
                return

            with open(CHUNKS_PATH, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
            self._chunks = [ChunkRecord.from_dict(c) for c in raw.get("chunks", [])]
            self._chunk_index = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            self._embedding_model = raw.get("embedding_model", "BGE-Large")
            self._dimension = raw.get("dimension", 0)

            if os.path.exists(META_PATH):
                with open(META_PATH, "r", encoding="utf-8") as fp:
                    meta = json.load(fp)
                self._embedding_model = meta.get("embedding_model", self._embedding_model)
                self._dimension = meta.get("dimension", self._dimension)

            self._rebuild_bm25()
            self._load_faiss()
            self._loaded = True

    def save(self) -> None:
        with _lock:
            os.makedirs(RAG_STORAGE_DIR, exist_ok=True)
            payload = {
                "chunks": [c.to_dict() for c in self._chunks],
                "embedding_model": self._embedding_model,
                "dimension": self._dimension,
            }
            with open(CHUNKS_PATH, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2, ensure_ascii=False)

            meta = {
                "embedding_model": self._embedding_model,
                "dimension": self._dimension,
                "chunk_count": len(self._chunks),
            }
            with open(META_PATH, "w", encoding="utf-8") as fp:
                json.dump(meta, fp, indent=2)

            self._save_faiss()

    def _rebuild_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        self._tokenized_corpus = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def _init_faiss(self, dimension: int) -> None:
        import faiss

        self._dimension = dimension
        self._faiss_index = faiss.IndexFlatIP(dimension)

    def _load_faiss(self) -> None:
        if not os.path.exists(FAISS_PATH) or self._dimension <= 0:
            self._faiss_index = None
            return
        import faiss

        self._faiss_index = faiss.read_index(FAISS_PATH)

    def _save_faiss(self) -> None:
        if self._faiss_index is None or self._faiss_index.ntotal == 0:
            if os.path.exists(FAISS_PATH):
                os.remove(FAISS_PATH)
            return
        import faiss

        faiss.write_index(self._faiss_index, FAISS_PATH)

    def add_chunks(
        self,
        records: List[ChunkRecord],
        vectors: List[List[float]],
        embedding_model: str,
    ) -> int:
        if not records:
            return 0
        if len(records) != len(vectors):
            raise ValueError("records and vectors length mismatch")

        self._ensure_loaded()
        with _lock:
            added = 0
            new_vectors = []
            for record, vector in zip(records, vectors):
                if record.chunk_id in self._chunk_index:
                    continue
                self._chunk_index[record.chunk_id] = len(self._chunks)
                self._chunks.append(record)
                new_vectors.append(vector)
                added += 1

            if added == 0:
                return 0

            dim = len(new_vectors[0])
            if self._faiss_index is None:
                self._init_faiss(dim)
            elif self._dimension != dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index={self._dimension}, new={dim}"
                )

            self._embedding_model = embedding_model
            arr = np.array(new_vectors, dtype=np.float32)
            import faiss
            faiss.normalize_L2(arr)
            self._faiss_index.add(arr)
            self._rebuild_bm25()
            self.save()
            return added

    def remove_document(self, document_id: str) -> int:
        self._ensure_loaded()
        with _lock:
            remaining = [c for c in self._chunks if c.document_id != document_id]
            removed = len(self._chunks) - len(remaining)
            if removed == 0:
                return 0
            self._chunks = remaining
            self._chunk_index = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            self._faiss_index = None
            self._dimension = 0
            self._rebuild_bm25()
            if os.path.exists(FAISS_PATH):
                os.remove(FAISS_PATH)
            self.save()
            return removed

    def clear(self) -> None:
        with _lock:
            self._chunks = []
            self._chunk_index = {}
            self._bm25 = None
            self._tokenized_corpus = []
            self._faiss_index = None
            self._dimension = 0
            for path in (CHUNKS_PATH, FAISS_PATH, META_PATH):
                if os.path.exists(path):
                    os.remove(path)
            self._loaded = True

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        self._ensure_loaded()
        idx = self._chunk_index.get(chunk_id)
        if idx is None:
            return None
        return self._chunks[idx]

    def all_chunks(self) -> List[ChunkRecord]:
        self._ensure_loaded()
        return list(self._chunks)

    def bm25_search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        self._ensure_loaded()
        if not self._bm25 or not self._chunks:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, float(score)) for idx, score in ranked[:k] if score > 0]

    def vector_search(self, vector: List[float], k: int = 10) -> List[Tuple[int, float]]:
        self._ensure_loaded()
        if self._faiss_index is None or self._faiss_index.ntotal == 0:
            return []
        import faiss

        q = np.array([vector], dtype=np.float32)
        faiss.normalize_L2(q)
        scores, indices = self._faiss_index.search(q, min(k, self._faiss_index.ntotal))
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append((int(idx), float(score)))
        return results

    def stats(self) -> dict:
        self._ensure_loaded()
        doc_ids = {c.document_id for c in self._chunks}
        return {
            "chunk_count": len(self._chunks),
            "document_count": len(doc_ids),
            "embedding_model": self._embedding_model,
            "dimension": self._dimension,
            "has_vector_index": self._faiss_index is not None and self._faiss_index.ntotal > 0,
            "has_bm25_index": self._bm25 is not None,
        }


_store: Optional[HybridRAGStore] = None


def get_rag_store() -> HybridRAGStore:
    global _store
    if _store is None:
        _store = HybridRAGStore()
        _store.load()
    return _store
