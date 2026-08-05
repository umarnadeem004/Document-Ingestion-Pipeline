"""Research agent — plans what to look up: a standalone retrieval query plus a
handful of sub-questions that drive multi-query retrieval.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from ..state import trace_entry

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _llm_research(query: str) -> Optional[Tuple[str, List[str], str]]:
    from rag.llm_client import get_llm_client

    client, model, _provider = get_llm_client()
    if client is None:
        return None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a research planning agent for a document Q&A system. "
                        "Given a user question, produce a JSON object with: "
                        '"standalone_query" (the question rewritten to be self-contained), '
                        '"sub_questions" (2-3 more specific questions that together cover what '
                        "needs to be retrieved to answer it), and \"notes\" (one short sentence "
                        "on your research plan). Respond with ONLY the JSON object."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.2,
            max_tokens=300,
        )
        text = (response.choices[0].message.content or "").strip()
        match = _JSON_RE.search(text)
        if not match:
            return None
        data = json.loads(match.group(0))
        standalone = str(data.get("standalone_query") or query).strip()
        sub_questions = [str(q).strip() for q in data.get("sub_questions", []) if str(q).strip()]
        notes = str(data.get("notes") or "").strip()
        return standalone, (sub_questions[:3] or [standalone]), notes
    except Exception:
        return None


def research_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from rag.multi_query import generate_multi_queries
    from rag.query_rewriter import rewrite_query

    t0 = time.perf_counter()
    query = state["sanitized_query"]
    use_llm = state.get("use_llm", True)

    result = _llm_research(query) if use_llm else None
    if result is not None:
        standalone, sub_questions, notes = result
        status = "ok"
    else:
        standalone = rewrite_query(query, use_llm=False)
        sub_questions = generate_multi_queries(standalone, use_llm=False, max_queries=3)
        notes = "Rule-based fallback (no LLM key configured or LLM planning failed)."
        status = "fallback"

    latency = (time.perf_counter() - t0) * 1000
    return {
        "retrieval_query": standalone,
        "sub_questions": sub_questions,
        "research_notes": notes,
        "agent_trace": [trace_entry("research", status, latency, output=notes)],
    }
