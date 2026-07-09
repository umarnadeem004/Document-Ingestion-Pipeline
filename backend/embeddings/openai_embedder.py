"""OpenAI embeddings (optional — requires OPENAI_API_KEY env var)."""
from __future__ import annotations

import os
from typing import List, Optional

from .base import BaseEmbedder, EmbeddingModelInfo

_OPENAI_MODEL = "text-embedding-3-small"
_OPENAI_DIM = 1536


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client = None

    @property
    def name(self) -> str:
        return "OpenAI-Embeddings"

    @property
    def dimension(self) -> int:
        return _OPENAI_DIM

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def info(self) -> EmbeddingModelInfo:
        if self.available:
            return EmbeddingModelInfo(name=self.name, dimension=self.dimension, available=True)
        return EmbeddingModelInfo(
            name=self.name,
            dimension=self.dimension,
            available=False,
            skip_reason="OPENAI_API_KEY not set — skipping OpenAI embeddings",
        )

    def _ensure_client(self) -> None:
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)

    def embed(self, texts: List[str], *, is_query: bool = False) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_client()
        response = self._client.embeddings.create(model=_OPENAI_MODEL, input=texts)
        return [item.embedding for item in response.data]
