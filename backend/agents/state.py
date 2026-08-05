"""Shared state schema for the LangGraph multi-agent workflow."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # Input
    query: str
    chat_history: List[Dict[str, str]]
    top_k: int
    retrieve_k: int
    use_llm: bool

    # security_input
    sanitized_query: str
    input_blocked: bool
    input_block_reason: str

    # research
    retrieval_query: str
    sub_questions: List[str]
    research_notes: str

    # retrieve
    contexts: List[Any]  # List[RetrievedChunk]
    citations: List[Any]  # List[Citation]

    # summarize
    draft_answer: str

    # validate
    validation_score: float
    validation_passed: bool
    validation_feedback: str
    unsupported_claims: List[str]
    retry_count: int
    max_retries: int

    # security_output
    final_answer: str
    output_blocked: bool
    output_block_reason: str

    # Diagnostics — each node appends one entry; LangGraph concatenates via the reducer.
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]
    error: Optional[str]


def initial_state(
    query: str,
    *,
    top_k: int = 5,
    retrieve_k: int = 12,
    use_llm: bool = True,
    max_retries: int = 2,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> AgentState:
    return AgentState(
        query=query,
        chat_history=chat_history or [],
        top_k=top_k,
        retrieve_k=retrieve_k,
        use_llm=use_llm,
        retry_count=0,
        max_retries=max_retries,
        agent_trace=[],
    )


def trace_entry(agent: str, status: str, latency_ms: float, **extra: Any) -> Dict[str, Any]:
    entry = {"agent": agent, "status": status, "latency_ms": round(latency_ms, 2)}
    entry.update(extra)
    return entry
