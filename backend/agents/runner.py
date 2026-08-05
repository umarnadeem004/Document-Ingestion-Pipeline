"""Entry point for running the compiled LangGraph multi-agent workflow."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .state import initial_state


@dataclass
class AgentWorkflowResult:
    query: str
    answer: Optional[str]
    citations: List[Any]
    trace: List[Dict[str, Any]]
    timings_ms: Dict[str, float]
    retries: int
    validation_score: Optional[float]
    input_blocked: bool
    output_blocked: bool
    answer_error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "trace": self.trace,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "retries": self.retries,
            "validation_score": self.validation_score,
            "input_blocked": self.input_blocked,
            "output_blocked": self.output_blocked,
            "answer_error": self.answer_error,
        }


def run_agent_workflow(
    query: str,
    *,
    top_k: int = 5,
    retrieve_k: int = 12,
    use_llm: bool = True,
    max_retries: int = 2,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> AgentWorkflowResult:
    from .graph import get_agent_graph

    graph = get_agent_graph()
    state = initial_state(
        query,
        top_k=top_k,
        retrieve_k=retrieve_k,
        use_llm=use_llm,
        max_retries=max_retries,
        chat_history=chat_history,
    )

    t0 = time.perf_counter()
    final_state = graph.invoke(state, config={"recursion_limit": 25})
    total_ms = (time.perf_counter() - t0) * 1000

    if final_state.get("input_blocked"):
        reason = final_state.get("input_block_reason")
        return AgentWorkflowResult(
            query=query,
            answer=f"Blocked by safety policy: {reason}",
            citations=[],
            trace=final_state.get("agent_trace", []),
            timings_ms={"total_ms": total_ms},
            retries=0,
            validation_score=None,
            input_blocked=True,
            output_blocked=False,
            answer_error=f"Security Block: {reason}",
        )

    answer_error = None
    if final_state.get("output_blocked"):
        answer_error = f"Security Sanitization: {final_state.get('output_block_reason')}"

    return AgentWorkflowResult(
        query=query,
        answer=final_state.get("final_answer"),
        citations=final_state.get("citations", []),
        trace=final_state.get("agent_trace", []),
        timings_ms={"total_ms": total_ms},
        retries=final_state.get("retry_count", 0),
        validation_score=final_state.get("validation_score"),
        input_blocked=False,
        output_blocked=bool(final_state.get("output_blocked")),
        answer_error=answer_error,
    )
