"""Retrieval agent — hybrid BM25+vector search over the research agent's
sub-questions, merged via RRF and reranked. On a validation-triggered retry,
the search window widens instead of just repeating the same query.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from ..state import trace_entry


def retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from embeddings.local_models import BGEEmbedder
    from rag.citations import generate_citations
    from rag.hybrid_search import hybrid_search, merge_multi_query_results
    from rag.reranker import rerank_contexts
    from rag.store import get_rag_store

    t0 = time.perf_counter()
    store = get_rag_store()
    top_k = state.get("top_k", 5)
    retrieve_k = state.get("retrieve_k", 12) + (state.get("retry_count", 0) * 6)

    if store.chunk_count == 0:
        latency = (time.perf_counter() - t0) * 1000
        return {
            "contexts": [],
            "citations": [],
            "agent_trace": [trace_entry("retrieval", "empty_index", latency)],
        }

    sub_questions = state.get("sub_questions") or [state["retrieval_query"]]
    embedder = BGEEmbedder()
    vectors = embedder.embed(sub_questions, is_query=True)

    per_query = [
        hybrid_search(store, q, vec, top_k=retrieve_k)
        for q, vec in zip(sub_questions, vectors)
    ]
    merged = merge_multi_query_results(per_query, top_k=retrieve_k) if len(per_query) > 1 else (per_query[0] if per_query else [])
    contexts = rerank_contexts(state["retrieval_query"], merged, top_k=top_k)
    citations = generate_citations(state["retrieval_query"], contexts)

    latency = (time.perf_counter() - t0) * 1000
    return {
        "contexts": contexts,
        "citations": citations,
        "agent_trace": [
            trace_entry("retrieval", "ok", latency, output=f"{len(contexts)} chunks retrieved")
        ],
    }
