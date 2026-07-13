"""End-to-end Advanced RAG pipeline orchestrator."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from embeddings.local_models import BGEEmbedder

from .citations import format_answer_with_citations, generate_citations
from .graph_rag import graph_expand
from .hybrid_search import hybrid_search, merge_multi_query_results
from .models import ChunkRecord, RAGQueryResult, RetrievedChunk
from .multi_query import generate_multi_queries
from .query_rewriter import rewrite_query
from .reranker import rerank_contexts
from .store import get_rag_store


def _get_embedder():
    return BGEEmbedder()


def _generate_answer(query: str, contexts: List[RetrievedChunk], citations) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or not contexts:
        return _fallback_answer(query, contexts, citations)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        context_block = "\n\n".join(
            f"[{i}] ({c.chunk.document_name}) {c.chunk.text[:800]}"
            for i, c in enumerate(contexts, start=1)
        )
        response = client.chat.completions.create(
            model=os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question using only the provided context. "
                        "Cite sources using [1], [2], etc. If unsure, say you don't know."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nContext:\n{context_block}",
                },
            ],
            temperature=0.2,
            max_tokens=500,
        )
        answer = (response.choices[0].message.content or "").strip()
        return format_answer_with_citations(answer, citations)
    except Exception:
        return _fallback_answer(query, contexts, citations)


def _fallback_answer(query: str, contexts: List[RetrievedChunk], citations) -> str:
    if not contexts:
        return "No relevant documents found in the index. Upload and index documents first."

    lines = [f"Retrieved context for: {query}", ""]
    for c in contexts[:3]:
        lines.append(f"- {c.chunk.document_name}: {c.chunk.text[:240]}...")
    lines.append("")
    lines.append("Set OPENAI_API_KEY for synthesized answers with citations.")
    return "\n".join(lines)


def run_rag_query(
    query: str,
    *,
    top_k: int = 5,
    retrieve_k: int = 12,
    use_query_rewrite: bool = True,
    use_multi_query: bool = True,
    use_hybrid_search: bool = True,
    use_reranking: bool = True,
    use_graph_rag: bool = False,
    generate_answer: bool = True,
    use_llm: bool = True,
) -> RAGQueryResult:
    """Execute the full Advanced RAG retrieval pipeline."""
    timings: Dict[str, float] = {}
    store = get_rag_store()

    if store.chunk_count == 0:
        return RAGQueryResult(
            query=query,
            rewritten_query=query,
            multi_queries=[query],
            contexts=[],
            citations=[],
            answer="RAG index is empty. Upload documents, then click “Index all uploaded documents” on the RAG Query tab.",
            graph_expanded_chunks=[],
            timings_ms={},
            config=_config_dict(locals()),
        )

    t0 = time.perf_counter()
    rewritten = rewrite_query(query, use_llm=use_llm) if use_query_rewrite else query.strip()
    timings["query_rewrite_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    multi_queries = (
        generate_multi_queries(rewritten, use_llm=use_llm, max_queries=4)
        if use_multi_query
        else [rewritten]
    )
    timings["multi_query_ms"] = (time.perf_counter() - t0) * 1000

    embedder = _get_embedder()
    t0 = time.perf_counter()
    query_vectors = {
        q: embedder.embed([q], is_query=True)[0] for q in multi_queries
    }
    timings["embedding_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    per_query_results: List[List[RetrievedChunk]] = []
    for q in multi_queries:
        qvec = query_vectors[q]
        if use_hybrid_search:
            hits = hybrid_search(store, q, qvec, top_k=retrieve_k)
        else:
            hits = hybrid_search(store, q, qvec, top_k=retrieve_k, bm25_weight=0.0, vector_weight=1.0)
        per_query_results.append(hits)

    if use_multi_query and len(per_query_results) > 1:
        merged = merge_multi_query_results(per_query_results, top_k=retrieve_k)
    else:
        merged = per_query_results[0] if per_query_results else []
    timings["hybrid_search_ms"] = (time.perf_counter() - t0) * 1000

    graph_expanded_ids: List[str] = []
    if use_graph_rag and merged:
        t0 = time.perf_counter()
        extra_ids, _entities = graph_expand(
            store,
            rewritten,
            [c.chunk.chunk_id for c in merged[:3]],
            enabled=True,
        )
        graph_expanded_ids = extra_ids
        existing = {c.chunk.chunk_id for c in merged}
        for chunk_id in extra_ids:
            if chunk_id in existing:
                continue
            chunk = store.get_chunk(chunk_id)
            if chunk:
                merged.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=0.1,
                        retrieval_source="graph_rag",
                        rank=len(merged) + 1,
                    )
                )
        timings["graph_rag_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if use_reranking:
        final_contexts = rerank_contexts(rewritten, merged, top_k=top_k)
    else:
        final_contexts = merged[:top_k]
    timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    citations = generate_citations(rewritten, final_contexts)
    answer = _generate_answer(rewritten, final_contexts, citations) if generate_answer else None
    timings["answer_ms"] = (time.perf_counter() - t0) * 1000

    return RAGQueryResult(
        query=query,
        rewritten_query=rewritten,
        multi_queries=multi_queries,
        contexts=final_contexts,
        citations=citations,
        answer=answer,
        graph_expanded_chunks=graph_expanded_ids,
        timings_ms=timings,
        config=_config_dict(locals()),
    )


def _config_dict(local_vars: dict) -> Dict[str, Any]:
    keys = [
        "top_k", "retrieve_k", "use_query_rewrite", "use_multi_query",
        "use_hybrid_search", "use_reranking", "use_graph_rag", "generate_answer", "use_llm",
    ]
    return {k: local_vars.get(k) for k in keys}
