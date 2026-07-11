"""Sentence-transformers embedders (BGE, E5, Instructor-XL)."""
from __future__ import annotations

from typing import List, Optional

from .base import BaseEmbedder, EmbeddingModelInfo

_MODEL_CACHE = {}


def clear_model_cache() -> None:
    """Free memory between benchmark runs."""
    _MODEL_CACHE.clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_model(model_id: str):
    if model_id not in _MODEL_CACHE:
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import hf_cache  # noqa: F401 — prefer E: HF_HOME before downloads
        from sentence_transformers import SentenceTransformer
        # Default to CPU: benchmark corpora are small and typical dev GPUs
        # (<= 4GB) OOM when loading multiple large embedding models.
        device = os.environ.get("EMBEDDING_DEVICE", "cpu")
        _MODEL_CACHE[model_id] = SentenceTransformer(model_id, device=device)
    return _MODEL_CACHE[model_id]


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_id: str,
        display_name: str,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
    ):
        self._model_id = model_id
        self._display_name = display_name
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._model = None
        self._dim: Optional[int] = None

    @property
    def name(self) -> str:
        return self._display_name

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._ensure_loaded()
        return self._dim  # type: ignore[return-value]

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self._model = _load_model(self._model_id)
            self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str], *, is_query: bool = False) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        prefix = self._query_prefix if is_query else self._passage_prefix
        inputs = [f"{prefix}{t}" if prefix else t for t in texts]
        vectors = self._model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]


class BGEEmbedder(SentenceTransformerEmbedder):
    def __init__(self):
        super().__init__("BAAI/bge-large-en-v1.5", "BGE-Large", query_prefix="Represent this sentence for searching relevant passages: ")


class E5Embedder(SentenceTransformerEmbedder):
    def __init__(self):
        super().__init__(
            "intfloat/e5-large-v2",
            "E5-Large",
            query_prefix="query: ",
            passage_prefix="passage: ",
        )


class InstructorEmbedder(SentenceTransformerEmbedder):
    """Instructor-XL expects instruction + text pairs."""

    INSTRUCTION = "Represent the document for retrieval:"

    def __init__(self):
        super().__init__("hkunlp/instructor-xl", "Instructor-XL")

    def embed(self, texts: List[str], *, is_query: bool = False) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        instruction = "Represent the question for retrieving supporting documents:" if is_query else self.INSTRUCTION
        pairs = [[instruction, t] for t in texts]
        vectors = self._model.encode(pairs, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]
