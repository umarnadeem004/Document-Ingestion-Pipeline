"""Citation generation from retrieved chunks."""
from __future__ import annotations

import re
from typing import List, Optional

from .models import Citation, RetrievedChunk

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _best_excerpt(text: str, query: str, max_len: int = 280) -> str:
    sentences = _SENTENCE_SPLIT.split(text.strip())
    if not sentences:
        return text[:max_len]

    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    best = sentences[0]
    best_score = -1
    for sentence in sentences:
        terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
        score = len(query_terms & terms)
        if score > best_score:
            best_score = score
            best = sentence

    excerpt = best.strip()
    if len(excerpt) > max_len:
        excerpt = excerpt[: max_len - 3] + "..."
    return excerpt


def generate_citations(
    query: str,
    contexts: List[RetrievedChunk],
) -> List[Citation]:
    citations: List[Citation] = []
    for i, ctx in enumerate(contexts, start=1):
        page_hint: Optional[str] = None
        meta = ctx.chunk.metadata or {}
        if "page_number" in meta:
            page_hint = str(meta["page_number"])
        elif "page" in meta:
            page_hint = str(meta["page"])

        citations.append(
            Citation(
                citation_id=f"[{i}]",
                document_id=ctx.chunk.document_id,
                document_name=ctx.chunk.document_name,
                chunk_id=ctx.chunk.chunk_id,
                excerpt=_best_excerpt(ctx.chunk.text, query),
                relevance_score=ctx.rerank_score or ctx.score,
                page_hint=page_hint,
            )
        )
    return citations


def format_answer_with_citations(
    answer: str,
    citations: List[Citation],
) -> str:
    """Append citation reference lines immediately after the generated answer."""
    if not citations:
        return answer
    lines = [answer.rstrip(), "", "Citations:"]
    for c in citations:
        page = f", p. {c.page_hint}" if c.page_hint else ""
        lines.append(f"{c.citation_id} {c.document_name}{page} — {c.excerpt}")
    return "\n".join(lines)


def format_citation_lines(citations: List[Citation]) -> List[str]:
    """One display line per citation."""
    lines: List[str] = []
    for c in citations:
        page = f", p. {c.page_hint}" if c.page_hint else ""
        lines.append(f"{c.citation_id} {c.document_name}{page} — {c.excerpt}")
    return lines

