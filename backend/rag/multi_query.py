"""Multi-query generation for broader retrieval coverage."""
from __future__ import annotations

import re
from typing import List


_WH_TOPIC = re.compile(
    r"^(?:what|who|where|when|why|how)\s+"
    r"(?:is|are|was|were|do|does|did|can|could|should|would|will)\s+"
    r"(.+?)\s*$",
    re.IGNORECASE,
)
_VERB_TOPIC = re.compile(
    r"^(?:explain|describe|define|summarize|overview of)\s+(.+?)\s*$",
    re.IGNORECASE,
)


def _topic_phrase(query: str) -> str:
    """Pull the subject out of a question so templates don't wrap the whole question."""
    q = query.strip().rstrip("?").strip()
    if not q:
        return q
    match = _WH_TOPIC.match(q) or _VERB_TOPIC.match(q)
    if match:
        return match.group(1).strip()
    return q


def _template_variants(query: str) -> List[str]:
    q = query.strip()
    if not q:
        return []

    topic = _topic_phrase(q)
    variants = [q]
    if topic and topic.lower() != q.lower().rstrip("?"):
        variants.append(topic)

    lower_topic = topic.lower()
    variants.extend(
        [
            f"What is {topic}?",
            f"How does {topic} work?",
            f"Explain {topic}",
            f"Overview of {topic}",
        ]
    )

    # Skip templates that only restate a near-identical question.
    seen = set()
    unique: List[str] = []
    for v in variants:
        key = re.sub(r"[?\s]+$", "", v.lower()).strip()
        if not key or key in seen:
            continue
        # Drop awkward doubles like "what is what is X"
        if re.search(r"\b(what is|how does|explain|overview of)\s+\1\b", key):
            continue
        if key.startswith("what is what ") or key.startswith("how does what "):
            continue
        if key.startswith("explain what is ") or key.startswith("overview of what is "):
            continue
        seen.add(key)
        unique.append(v)
    return unique[:4]


def _openai_multi_query(query: str, count: int = 3) -> List[str]:
    try:
        from .llm_client import get_llm_client

        client, model, _provider = get_llm_client()
        if client is None:
            return []
        response = client.chat.completions.create(
            model=model,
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
