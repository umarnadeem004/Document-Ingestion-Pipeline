"""Security agent (input gate) — hard-blocks unsafe queries before any retrieval/LLM cost."""
from __future__ import annotations

import time
from typing import Any, Dict

from ..state import trace_entry


def security_input_node(state: Dict[str, Any]) -> Dict[str, Any]:
    from guardrails.detector import check_input_safety

    t0 = time.perf_counter()
    is_safe, reason, sanitized = check_input_safety(state["query"])
    latency = (time.perf_counter() - t0) * 1000

    return {
        "sanitized_query": sanitized,
        "input_blocked": not is_safe,
        "input_block_reason": reason,
        "agent_trace": [
            trace_entry(
                "security_input",
                "blocked" if not is_safe else "ok",
                latency,
                reason=reason or None,
            )
        ],
    }
