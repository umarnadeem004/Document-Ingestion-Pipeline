"""Summarization agent — synthesizes a draft answer from retrieved contexts only.
Citations are attached later (after validation) so the text the validation agent
fact-checks stays free of citation markup.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from ..state import trace_entry


def _fallback_answer(contexts: List[Any]) -> str:
    if not contexts:
        return "No relevant documents found in the index. Upload and index documents first."
    lines = ["Retrieved context:"]
    for c in contexts[:3]:
        lines.append(f"- {c.chunk.document_name}: {c.chunk.text[:240]}...")
    return "\n".join(lines)


def summarization_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from rag.llm_client import get_llm_client

    from ..validation_logic import is_refusal

    t0 = time.perf_counter()
    contexts = state.get("contexts") or []
    use_llm = state.get("use_llm", True)

    client = model = None
    if use_llm:
        client, model, _provider = get_llm_client()

    if client is None:
        answer = _fallback_answer(contexts)
        status = "fallback"
    else:
        context_block = "\n\n".join(
            f"[{i}] ({c.chunk.document_name}) {c.chunk.text[:800]}"
            for i, c in enumerate(contexts, start=1)
        ) or "(no context retrieved)"
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict, context-bound summarization agent. Answer the "
                            "question using ONLY the document context below. If the context "
                            "does not contain the answer, reply exactly: \"I don't have context "
                            "of this if you would like to ask something else let me know.\" Do "
                            "not use outside knowledge. Do not add citation markers yourself."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {state['query']}\n\nDocument context:\n{context_block}",
                    },
                ],
                temperature=0.2,
                max_tokens=500,
            )
            answer = (response.choices[0].message.content or "").strip() or _fallback_answer(contexts)
            status = "ok"
        except Exception:
            answer = _fallback_answer(contexts)
            status = "error"

    latency = (time.perf_counter() - t0) * 1000
    update: Dict[str, Any] = {
        "draft_answer": answer,
        "agent_trace": [trace_entry("summarization", status, latency)],
    }
    # A refusal makes no claims, so it shouldn't carry a "Citations:" block either.
    if is_refusal(answer):
        update["citations"] = []
    return update
