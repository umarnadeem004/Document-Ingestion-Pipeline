"""Query rewriting for improved retrieval."""
from __future__ import annotations

import os
import re
from typing import Optional


def _rule_based_rewrite(query: str) -> str:
    q = query.strip()
    if not q:
        return q

    q = re.sub(r"\s+", " ", q)

    expansions = {
        r"\bml\b": "machine learning",
        r"\bai\b": "artificial intelligence",
        r"\bdl\b": "deep learning",
        r"\bnlp\b": "natural language processing",
        r"\brag\b": "retrieval augmented generation",
        r"\bocr\b": "optical character recognition",
        r"\bapi\b": "application programming interface",
    }
    lower = q.lower()
    for pattern, replacement in expansions.items():
        lower = re.sub(pattern, replacement, lower, flags=re.IGNORECASE)

    if "?" not in q and not lower.startswith(("what", "how", "why", "when", "where", "who", "explain", "describe")):
        if len(lower.split()) <= 6:
            lower = f"information about {lower}"

    return lower.strip()


def _openai_rewrite(query: str) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user query for document retrieval. "
                        "Expand abbreviations, fix typos, keep the same intent. "
                        "Return only the rewritten query, no explanation."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.2,
            max_tokens=120,
        )
        text = (response.choices[0].message.content or "").strip()
        return text or None
    except Exception:
        return None


def rewrite_query(query: str, *, use_llm: bool = True) -> str:
    """Rewrite query using LLM when available, else rule-based expansion."""
    if use_llm:
        llm_result = _openai_rewrite(query)
        if llm_result:
            return llm_result
    return _rule_based_rewrite(query)
