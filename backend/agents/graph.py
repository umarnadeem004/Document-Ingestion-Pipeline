"""Builds the LangGraph StateGraph wiring the 5 agents together.

    START -> security_input --[blocked]--> END
                             --[proceed]--> research -> retrieve -> summarize -> validate
                                                            ^                        |
                                                            |-------[retry]----------|
                                                                                     |--[proceed]--> security_output -> END
"""
from __future__ import annotations

from .state import AgentState


def _route_after_input_security(state: AgentState) -> str:
    return "blocked" if state.get("input_blocked") else "proceed"


def _route_after_validation(state: AgentState) -> str:
    if state.get("validation_passed") or state.get("retry_count", 0) >= state.get("max_retries", 2):
        return "proceed"
    return "retry"


def build_agent_graph():
    from langgraph.graph import END, START, StateGraph

    from .nodes.research import research_node
    from .nodes.retrieval import retrieval_node
    from .nodes.security_input import security_input_node
    from .nodes.security_output import security_output_node
    from .nodes.summarization import summarization_node
    from .nodes.validation import validation_node

    graph = StateGraph(AgentState)
    graph.add_node("security_input", security_input_node)
    graph.add_node("research", research_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("summarize", summarization_node)
    graph.add_node("validate", validation_node)
    graph.add_node("security_output", security_output_node)

    graph.add_edge(START, "security_input")
    graph.add_conditional_edges(
        "security_input",
        _route_after_input_security,
        {"blocked": END, "proceed": "research"},
    )
    graph.add_edge("research", "retrieve")
    graph.add_edge("retrieve", "summarize")
    graph.add_edge("summarize", "validate")
    graph.add_conditional_edges(
        "validate",
        _route_after_validation,
        {"retry": "retrieve", "proceed": "security_output"},
    )
    graph.add_edge("security_output", END)
    return graph.compile()


_compiled_graph = None


def get_agent_graph():
    """Lazy singleton, mirrors rag/store.py's get_rag_store() pattern."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_agent_graph()
    return _compiled_graph
