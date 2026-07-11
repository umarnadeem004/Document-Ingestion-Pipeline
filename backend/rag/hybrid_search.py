"""Hybrid BM25 + vector search with reciprocal rank fusion."""
from __future__ import annotations

from typing import Dict, List, Tuple

from .models import ChunkRecord, RetrievedChunk
from .store import HybridRAGStore

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[str, float]]],
    k: int = 60,
) -> Dict[str, float]:
    """Fuse multiple ranked lists by chunk_id using RRF."""
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (chunk_id, _raw_score) in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(
    store: HybridRAGStore,
    query: str,
    query_vector: List[float],
    *,
    top_k: int = 10,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> List[RetrievedChunk]:
    """Run BM25 and vector search, fuse with RRF, return top_k chunks."""
    chunks = store.all_chunks()
    if not chunks:
        return []

    fetch_k = max(top_k * 3, 20)

    bm25_hits = store.bm25_search(query, k=fetch_k)
    vector_hits = store.vector_search(query_vector, k=fetch_k)

    bm25_ranked = [(chunks[idx].chunk_id, score) for idx, score in bm25_hits]
    vector_ranked = [(chunks[idx].chunk_id, score) for idx, score in vector_hits]

    bm25_map = {chunks[idx].chunk_id: score for idx, score in bm25_hits}
    vector_map = {chunks[idx].chunk_id: score for idx, score in vector_hits}

    if bm25_ranked and vector_ranked:
        fused = reciprocal_rank_fusion([bm25_ranked, vector_ranked])
    elif bm25_ranked:
        fused = {cid: 1.0 / (RRF_K + i) for i, (cid, _) in enumerate(bm25_ranked, 1)}
    elif vector_ranked:
        fused = {cid: 1.0 / (RRF_K + i) for i, (cid, _) in enumerate(vector_ranked, 1)}
    else:
        return []

    # Optional weighted score blend on top of RRF ordering
    for chunk_id in list(fused.keys()):
        b = bm25_map.get(chunk_id, 0.0)
        v = vector_map.get(chunk_id, 0.0)
        if b > 0 or v > 0:
            max_b = max(bm25_map.values()) if bm25_map else 1.0
            max_v = max(vector_map.values()) if vector_map else 1.0
            norm_b = b / max_b if max_b else 0.0
            norm_v = v / max_v if max_v else 0.0
            fused[chunk_id] += bm25_weight * norm_b + vector_weight * norm_v

    ranked_ids = sorted(fused.keys(), key=lambda cid: fused[cid], reverse=True)[:top_k]
    chunk_by_id = {c.chunk_id: c for c in chunks}

    results: List[RetrievedChunk] = []
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        chunk = chunk_by_id.get(chunk_id)
        if not chunk:
            continue
        results.append(
            RetrievedChunk(
                chunk=chunk,
                score=fused[chunk_id],
                bm25_score=bm25_map.get(chunk_id, 0.0),
                vector_score=vector_map.get(chunk_id, 0.0),
                retrieval_source="hybrid",
                rank=rank,
            )
        )
    return results


def merge_multi_query_results(
    result_lists: List[List[RetrievedChunk]],
    top_k: int = 10,
) -> List[RetrievedChunk]:
    """Merge results from multiple queries using RRF on chunk_id."""
    ranked_lists = []
    for results in result_lists:
        ranked_lists.append([(r.chunk.chunk_id, r.score) for r in results])

    fused = reciprocal_rank_fusion(ranked_lists)
    chunk_map: Dict[str, RetrievedChunk] = {}
    for results in result_lists:
        for r in results:
            if r.chunk.chunk_id not in chunk_map:
                chunk_map[r.chunk.chunk_id] = r

    ranked_ids = sorted(fused.keys(), key=lambda cid: fused[cid], reverse=True)[:top_k]
    merged: List[RetrievedChunk] = []
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        base = chunk_map[chunk_id]
        merged.append(
            RetrievedChunk(
                chunk=base.chunk,
                score=fused[chunk_id],
                bm25_score=base.bm25_score,
                vector_score=base.vector_score,
                retrieval_source="multi_query_hybrid",
                rank=rank,
            )
        )
    return merged
