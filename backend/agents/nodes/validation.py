"""Validation agent — checks the draft answer's claims against retrieved contexts,
routing back to retrieval on failure (up to max_retries, enforced by graph.py)."""
from __future__ import annotations

import time
from typing import Any, Dict

from ..state import trace_entry
from ..validation_logic import score_answer_support


def validation_node(state: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    result = score_answer_support(
        state["query"],
        state.get("draft_answer", ""),
        state.get("contexts") or [],
        use_llm=state.get("use_llm", True),
    )
    latency = (time.perf_counter() - t0) * 1000

    update: Dict[str, Any] = {
        "validation_score": result.score,
        "validation_passed": result.passed,
        "validation_feedback": result.feedback,
        "unsupported_claims": result.unsupported_claims,
        "agent_trace": [
            trace_entry(
                "validation",
                "passed" if result.passed else "failed",
                latency,
                score=round(result.score, 3),
            )
        ],
    }
    if not result.passed:
        update["retry_count"] = state.get("retry_count", 0) + 1
    return update
