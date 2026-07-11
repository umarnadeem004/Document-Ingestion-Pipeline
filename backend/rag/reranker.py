"""Cross-encoder reranking of retrieved contexts."""
from __future__ import annotations

from typing import List, Optional

from .models import RetrievedChunk

_cross_encoder = None
_cross_encoder_failed = False


def _get_cross_encoder():
    global _cross_encoder, _cross_encoder_failed
    if _cross_encoder_failed:
        return None
    if _cross_encoder is not None:
        return _cross_encoder
    try:
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import hf_cache  # noqa: F401
        from sentence_transformers import CrossEncoder

        model_name = os.environ.get("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        _cross_encoder = CrossEncoder(model_name)
        return _cross_encoder
    except Exception:
        _cross_encoder_failed = True
        return None


def rerank_contexts(
    query: str,
    contexts: List[RetrievedChunk],
    *,
    top_k: int = 5,
) -> List[RetrievedChunk]:
    """Rerank with cross-encoder; fallback to original hybrid scores."""
    if not contexts:
        return []

    model = _get_cross_encoder()
    if model is None:
        return contexts[:top_k]

    pairs = [[query, c.chunk.text] for c in contexts]
    scores = model.predict(pairs)

    reranked = []
    for ctx, score in zip(contexts, scores):
        reranked.append(
            RetrievedChunk(
                chunk=ctx.chunk,
                score=float(score),
                bm25_score=ctx.bm25_score,
                vector_score=ctx.vector_score,
                rerank_score=float(score),
                retrieval_source=ctx.retrieval_source + "+rerank",
                rank=ctx.rank,
            )
        )

    reranked.sort(key=lambda c: c.rerank_score, reverse=True)
    for i, ctx in enumerate(reranked[:top_k], start=1):
        ctx.rank = i
    return reranked[:top_k]
