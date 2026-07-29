"""Persistent hybrid retrieval store (BM25 + FAISS)."""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import ChunkRecord

DEFAULT_RAG_STORAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "storage", "rag")
EVAL_RAG_STORAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "storage", "rag_eval")

# Reentrant: add_chunks/remove_document hold the lock then call save().
_lock = threading.RLock()
# Unicode letters/digits so BM25 works for Arabic/Urdu as well as Latin.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t.strip()]


class HybridRAGStore:
    """In-memory BM25 + FAISS index with JSON + numpy persistence."""

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_RAG_STORAGE_DIR)
        self.chunks_path = os.path.join(self.storage_dir, "chunks.json")
        self.faiss_path = os.path.join(self.storage_dir, "faiss.index")
        self.meta_path = os.path.join(self.storage_dir, "meta.json")
        self.vectors_path = os.path.join(self.storage_dir, "vectors.npy")

        self._chunks: List[ChunkRecord] = []
        self._chunk_index: Dict[str, int] = {}
        self._vectors: Optional[np.ndarray] = None  # shape (n, dim), L2-normalized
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
            if not os.path.exists(self.chunks_path):
                self._chunks = []
                self._chunk_index = {}
                self._vectors = None
                self._rebuild_bm25()
                self._faiss_index = None
                self._loaded = True
                return

            with open(self.chunks_path, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
            self._chunks = [ChunkRecord.from_dict(c) for c in raw.get("chunks", [])]
            self._chunk_index = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            self._embedding_model = raw.get("embedding_model", "BGE-Large")
            self._dimension = raw.get("dimension", 0)

            if os.path.exists(self.meta_path):
                with open(self.meta_path, "r", encoding="utf-8") as fp:
                    meta = json.load(fp)
                self._embedding_model = meta.get("embedding_model", self._embedding_model)
                self._dimension = meta.get("dimension", self._dimension)

            self._load_vectors()
            self._rebuild_bm25()
            self._load_faiss()
            # Rebuild FAISS from persisted vectors if index file is missing but vectors exist.
            if self._faiss_index is None and self._vectors is not None and len(self._vectors):
                self._rebuild_faiss_from_vectors()
            self._loaded = True

    def save(self) -> None:
        with _lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        payload = {
            "chunks": [c.to_dict() for c in self._chunks],
            "embedding_model": self._embedding_model,
            "dimension": self._dimension,
        }
        with open(self.chunks_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, ensure_ascii=False)

        meta = {
            "embedding_model": self._embedding_model,
            "dimension": self._dimension,
            "chunk_count": len(self._chunks),
        }
        with open(self.meta_path, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2)

        self._save_vectors()
        self._save_faiss()

    def _load_vectors(self) -> None:
        if not os.path.exists(self.vectors_path) or not self._chunks:
            self._vectors = None
            return
        arr = np.load(self.vectors_path)
        if arr.ndim != 2 or arr.shape[0] != len(self._chunks):
            self._vectors = None
            return
        self._vectors = arr.astype(np.float32)
        self._dimension = int(arr.shape[1])

    def _save_vectors(self) -> None:
        if self._vectors is None or len(self._vectors) == 0:
            if os.path.exists(self.vectors_path):
                os.remove(self.vectors_path)
            return
        np.save(self.vectors_path, self._vectors.astype(np.float32))

    def _rebuild_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        self._tokenized_corpus = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def _init_faiss(self, dimension: int) -> None:
        import faiss

        self._dimension = dimension
        self._faiss_index = faiss.IndexFlatIP(dimension)

    def _rebuild_faiss_from_vectors(self) -> None:
        import faiss

        if self._vectors is None or len(self._vectors) == 0:
            self._faiss_index = None
            self._dimension = 0
            return
        dim = int(self._vectors.shape[1])
        self._init_faiss(dim)
        arr = np.ascontiguousarray(self._vectors, dtype=np.float32)
        faiss.normalize_L2(arr)
        self._vectors = arr
        self._faiss_index.add(arr)

    def _load_faiss(self) -> None:
        if not os.path.exists(self.faiss_path) or self._dimension <= 0:
            self._faiss_index = None
            return
        import faiss

        self._faiss_index = faiss.read_index(self.faiss_path)

    def _save_faiss(self) -> None:
        if self._faiss_index is None or self._faiss_index.ntotal == 0:
            if os.path.exists(self.faiss_path):
                os.remove(self.faiss_path)
            return
        import faiss

        faiss.write_index(self._faiss_index, self.faiss_path)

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
            arr = np.array(new_vectors, dtype=np.float32)
            import faiss

            faiss.normalize_L2(arr)

            if self._faiss_index is None:
                self._init_faiss(dim)
            elif self._dimension != dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index={self._dimension}, new={dim}"
                )

            self._embedding_model = embedding_model
            self._faiss_index.add(arr)
            if self._vectors is None or len(self._vectors) == 0:
                self._vectors = arr
            else:
                self._vectors = np.vstack([self._vectors, arr])

            self._rebuild_bm25()
            self._save_unlocked()
            return added

    def remove_document(self, document_id: str) -> int:
        self._ensure_loaded()
        with _lock:
            original_count = len(self._chunks)
            keep_idx = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            removed = original_count - len(keep_idx)
            if removed == 0:
                return 0

            self._chunks = [self._chunks[i] for i in keep_idx]
            self._chunk_index = {c.chunk_id: i for i, c in enumerate(self._chunks)}

            if self._vectors is not None and len(self._vectors) == original_count:
                self._vectors = self._vectors[keep_idx] if keep_idx else None
            else:
                self._vectors = None

            self._rebuild_bm25()
            if self._vectors is not None and len(self._vectors):
                self._rebuild_faiss_from_vectors()
            else:
                self._faiss_index = None
                self._dimension = 0
                if os.path.exists(self.faiss_path):
                    os.remove(self.faiss_path)

            self._save_unlocked()
            return removed

    def clear(self) -> None:
        with _lock:
            self._chunks = []
            self._chunk_index = {}
            self._vectors = None
            self._bm25 = None
            self._tokenized_corpus = []
            self._faiss_index = None
            self._dimension = 0
            for path in (self.chunks_path, self.faiss_path, self.meta_path, self.vectors_path):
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


def set_rag_store(store: Optional[HybridRAGStore]) -> None:
    """Replace the process-wide store singleton (used by isolated evaluation)."""
    global _store
    with _lock:
        _store = store


def make_eval_store() -> HybridRAGStore:
    """Return a store rooted at storage/rag_eval (does not touch the live index)."""
    store = HybridRAGStore(storage_dir=EVAL_RAG_STORAGE_DIR)
    store.load()
    return store
