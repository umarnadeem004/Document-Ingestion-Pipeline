"""End-to-end Advanced RAG pipeline orchestrator."""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from embeddings.local_models import BGEEmbedder

from .citations import format_answer_with_citations, generate_citations
from .graph_rag import graph_expand
from .hybrid_search import hybrid_search, merge_multi_query_results
from .models import RAGQueryResult, RetrievedChunk
from .multi_query import generate_multi_queries
from .query_rewriter import rewrite_query
from .reranker import rerank_contexts
from .store import get_rag_store


def _get_embedder():
    return BGEEmbedder()


def _generate_answer(
    query: str,
    contexts: List[RetrievedChunk],
    citations: List[Citation],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Optional[str], List[Citation], Optional[str]]:
    """
    Returns (answer, used_citations, answer_error).
    answer_error is set when synthesis was requested but LLM failed or key is missing.
    """
    import re
    from .llm_client import get_llm_client

    client, model, provider = get_llm_client()
    if client is None:
        return (
            _fallback_answer(query, contexts, citations),
            citations,
            "No LLM API key set (GROQ_API_KEY / OPENAI_API_KEY / XAI_API_KEY) — showing retrieved excerpts instead.",
        )

    context_block = ""
    if contexts:
        context_block = "\n\n".join(
            f"[{i}] ({c.chunk.document_name}) {c.chunk.text[:800]}"
            for i, c in enumerate(contexts, start=1)
        )

    try:
        system_content = (
            "You are a strict, context-bound assistant in a multi-turn chat. "
            "You must answer the user's questions ONLY using the document context provided below. "
            "If the document context does not contain the answer, or if no context is provided, "
            "you must ONLY reply exactly with: \"I don't have context of this if you would like to ask something else let me know.\" "
            "Do not explain what the provided context was about, do not apologize, and do not use your general knowledge. "
            "When you do answer using the context, cite sources using [1], [2], etc. "
            "Remember what the user asked before and stay consistent. "
            "Reply in the same language the user used when possible."
        )
        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": system_content,
            }
        ]
        # Keep recent turns so follow-ups like "tell me more" make sense.
        for turn in (chat_history or [])[-8:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:2000]})

        user_content = f"Question: {query}\n\n"
        if context_block:
            user_content += f"Document context:\n{context_block}"

        messages.append(
            {
                "role": "user",
                "content": user_content,
            }
        )
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=500,
        )
        answer = (response.choices[0].message.content or "").strip()
        
        # Only keep citations explicitly cited in the text
        used_citations = []
        for c in citations:
            if re.search(re.escape(c.citation_id), answer):
                used_citations.append(c)

        formatted = format_answer_with_citations(answer, used_citations)
        return formatted, used_citations, None
    except Exception as exc:
        return (
            _fallback_answer(query, contexts, citations),
            citations,
            f"LLM answer failed via {provider} ({type(exc).__name__}: {exc}). Showing retrieved excerpts instead.",
        )



def _resolve_followup_query(
    query: str,
    chat_history: Optional[List[Dict[str, str]]],
    *,
    use_llm: bool,
) -> str:
    """Turn short follow-ups into a standalone retrieval query using chat history."""
    history = chat_history or []
    if not history or not use_llm:
        return query.strip()

    # Skip if the new question already looks self-contained.
    if len(query.split()) >= 8 and not re.search(
        r"\b(it|this|that|those|they|he|she|more|also|same|above|previous)\b",
        query.lower(),
    ):
        return query.strip()

    from .llm_client import get_llm_client

    client, model, _provider = get_llm_client()
    if client is None:
        return query.strip()

    try:
        prior = []
        for turn in history[-6:]:
            role = turn.get("role", "")
            content = (turn.get("content") or "").strip()
            if role and content:
                prior.append(f"{role}: {content[:500]}")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the latest user message into one standalone search query "
                        "that includes needed context from the chat. "
                        "Return only the rewritten query, no quotes or explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Chat so far:\n"
                        + "\n".join(prior)
                        + f"\n\nLatest user message:\n{query}"
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=120,
        )
        text = (response.choices[0].message.content or "").strip().strip('"')
        return text or query.strip()
    except Exception:
        return query.strip()


def _fallback_answer(query: str, contexts: List[RetrievedChunk], citations) -> str:
    if not contexts:
        return "No relevant documents found in the index. Upload and index documents first."

    lines = [f"Retrieved context for: {query}", ""]
    for c in contexts[:3]:
        lines.append(f"- {c.chunk.document_name}: {c.chunk.text[:240]}...")
    if citations:
        lines.extend(["", "Citations:"])
        for c in citations:
            page = f", p. {c.page_hint}" if c.page_hint else ""
            lines.append(f"{c.citation_id} {c.document_name}{page} — {c.excerpt}")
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
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> RAGQueryResult:
    """Execute the full Advanced RAG retrieval pipeline."""
    timings: Dict[str, float] = {}
    store = get_rag_store()
    chat_history = chat_history or []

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
    # Only resolve follow-ups when there is prior chat (avoids an extra LLM call).
    if chat_history:
        standalone = _resolve_followup_query(query, chat_history, use_llm=use_llm)
    else:
        standalone = query.strip()
    timings["followup_resolve_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # Rule-based rewrite is enough for chat speed; LLM rewrite is redundant with follow-up resolve.
    rewritten = rewrite_query(standalone, use_llm=False) if use_query_rewrite else standalone.strip()
    timings["query_rewrite_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # Template variants only — LLM multi-query adds latency without much chat benefit.
    multi_queries = (
        generate_multi_queries(rewritten, use_llm=False, max_queries=3)
        if use_multi_query
        else [rewritten]
    )
    timings["multi_query_ms"] = (time.perf_counter() - t0) * 1000

    embedder = _get_embedder()
    t0 = time.perf_counter()
    # Batch-encode all query variants in one pass (much faster than N encode calls).
    vectors = embedder.embed(multi_queries, is_query=True)
    query_vectors = {q: vec for q, vec in zip(multi_queries, vectors)}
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

    answer = None
    answer_error = None
    t0 = time.perf_counter()
    citations = generate_citations(rewritten, final_contexts)
    if generate_answer:
        answer, citations, answer_error = _generate_answer(
            query,
            final_contexts,
            citations,
            chat_history=chat_history,
        )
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
        answer_error=answer_error,
    )


def _config_dict(local_vars: dict) -> Dict[str, Any]:
    keys = [
        "top_k", "retrieve_k", "use_query_rewrite", "use_multi_query",
        "use_hybrid_search", "use_reranking", "use_graph_rag", "generate_answer", "use_llm",
    ]
    return {k: local_vars.get(k) for k in keys}
