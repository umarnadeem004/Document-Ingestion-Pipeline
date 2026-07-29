"""Cross-encoder reranking of retrieved contexts."""
from __future__ import annotations

import os
from typing import List

from .models import RetrievedChunk

_cross_encoder = None
_cross_encoder_failed = False

# ms-marco MiniLM: clearly relevant usually > 0; unrelated often << 0.
_DEFAULT_MIN_SCORE = -1.0


def _get_cross_encoder():
    global _cross_encoder, _cross_encoder_failed
    if _cross_encoder_failed:
        return None
    if _cross_encoder is not None:
        return _cross_encoder
    try:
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
    min_score: float | None = None,
) -> List[RetrievedChunk]:
    """Rerank with cross-encoder; drop low-relevance hits; fallback to hybrid scores."""
    if not contexts:
        return []

    if min_score is None:
        min_score = float(os.environ.get("RAG_RERANK_MIN_SCORE", str(_DEFAULT_MIN_SCORE)))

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

    reranked.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else c.score, reverse=True)

    filtered = [
        c for c in reranked
        if (c.rerank_score if c.rerank_score is not None else c.score) >= min_score
    ]
    # Always keep the best hit so empty-index UX stays informative.
    if not filtered and reranked:
        filtered = reranked[:1]

    for i, ctx in enumerate(filtered[:top_k], start=1):
        ctx.rank = i
    return filtered[:top_k]
