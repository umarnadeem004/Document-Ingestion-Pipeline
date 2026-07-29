"""Data models for the Advanced RAG pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    chunk_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChunkRecord":
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            document_name=data["document_name"],
            text=data["text"],
            chunk_index=data.get("chunk_index", 0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RetrievedChunk:
    chunk: ChunkRecord
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0
    retrieval_source: str = "hybrid"
    rank: int = 0

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_dict(),
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "retrieval_source": self.retrieval_source,
            "rank": self.rank,
        }


@dataclass
class Citation:
    citation_id: str
    document_id: str
    document_name: str
    chunk_id: str
    excerpt: str
    relevance_score: float
    page_hint: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "chunk_id": self.chunk_id,
            "excerpt": self.excerpt,
            "relevance_score": round(self.relevance_score, 4),
            "page_hint": self.page_hint,
        }


@dataclass
class RAGQueryResult:
    query: str
    rewritten_query: str
    multi_queries: List[str]
    contexts: List[RetrievedChunk]
    citations: List[Citation]
    answer: Optional[str]
    graph_expanded_chunks: List[str]
    timings_ms: Dict[str, float]
    config: Dict[str, Any]
    answer_error: Optional[str] = None

    def to_dict(self) -> dict:
        payload = {
            "query": self.query,
            "rewritten_query": self.rewritten_query,
            "multi_queries": self.multi_queries,
            "contexts": [c.to_dict() for c in self.contexts],
            "citations": [c.to_dict() for c in self.citations],
            "answer": self.answer,
            "graph_expanded_chunks": self.graph_expanded_chunks,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "config": self.config,
        }
        if self.answer_error:
            payload["answer_error"] = self.answer_error
        return payload
