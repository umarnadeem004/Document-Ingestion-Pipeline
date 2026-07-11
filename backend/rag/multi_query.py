"""Multi-query generation for broader retrieval coverage."""
from __future__ import annotations

import os
import re
from typing import List


def _template_variants(query: str) -> List[str]:
    q = query.strip()
    if not q:
        return []

    variants = [q]
    lower = q.lower()

    if not lower.startswith("what"):
        variants.append(f"What is {q}?")
    if not lower.startswith("how"):
        variants.append(f"How does {q} work?")
    if "explain" not in lower:
        variants.append(f"Explain {q}")
    if "overview" not in lower:
        variants.append(f"Overview of {q}")

    # dedupe preserving order
    seen = set()
    unique = []
    for v in variants:
        key = v.lower()
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique[:4]


def _openai_multi_query(query: str, count: int = 3) -> List[str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return []
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Generate {count} diverse search queries that would help retrieve "
                        "relevant document passages for the user question. "
                        "One query per line, no numbering."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.5,
            max_tokens=200,
        )
        text = response.choices[0].message.content or ""
        lines = [re.sub(r"^\d+[\).\s-]+", "", ln.strip()) for ln in text.splitlines()]
        lines = [ln for ln in lines if ln]
        return lines[:count]
    except Exception:
        return []


def generate_multi_queries(query: str, *, use_llm: bool = True, max_queries: int = 4) -> List[str]:
    """Return multiple query variants including the original."""
    queries: List[str] = [query.strip()]

    if use_llm:
        queries.extend(_openai_multi_query(query, count=max_queries - 1))

    for variant in _template_variants(query):
        if variant.lower() not in {q.lower() for q in queries}:
            queries.append(variant)

    return queries[:max_queries]
