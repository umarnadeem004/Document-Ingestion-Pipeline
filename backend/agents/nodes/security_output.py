"""Security agent (output gate) — redacts/blocks unsafe content in the final answer."""
from __future__ import annotations

import time
from typing import Any, Dict

from ..state import trace_entry


def security_output_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from guardrails.detector import check_output_safety
    from rag.citations import format_answer_with_citations

    t0 = time.perf_counter()
    answer = state.get("draft_answer", "")
    citations = state.get("citations") or []
    formatted = format_answer_with_citations(answer, citations)

    is_safe, reason, sanitized = check_output_safety(formatted)
    latency = (time.perf_counter() - t0) * 1000

    return {
        "final_answer": sanitized,
        "output_blocked": not is_safe,
        "output_block_reason": reason,
        "agent_trace": [
            trace_entry(
                "security_output",
                "sanitized" if not is_safe else "ok",
                latency,
                reason=reason or None,
            )
        ],
    }
