"""Exports the compiled LangGraph workflow as a Mermaid diagram — this is the
'multi-agent workflow diagram' deliverable, generated straight from the graph
definition instead of drawn by hand (so it can never drift out of sync with graph.py).
"""
from __future__ import annotations


def export_workflow_diagram() -> str:
    from .graph import get_agent_graph

    graph = get_agent_graph()
    return graph.get_graph().draw_mermaid()
