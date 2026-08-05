"""Standalone CrewAI demo — the same 5 roles as the LangGraph pipeline, defined as
a collaborative Crew instead of a state graph. Not a full pipeline reimplementation:
each agent's work wraps the exact same underlying functions the LangGraph nodes use
(hybrid_search, score_answer_support, check_input_safety/check_output_safety), so
there's no duplicated retrieval/validation/security logic across the two frameworks.
"""
from __future__ import annotations

import json
from typing import Any, Dict


def _build_llm():
    from crewai import LLM

    from .llm_config import get_agent_llm_config

    config = get_agent_llm_config()
    if config is None:
        raise RuntimeError("No LLM API key configured (GROQ_API_KEY / OPENAI_API_KEY / XAI_API_KEY).")
    kwargs: Dict[str, Any] = {"model": config["litellm_model"], "api_key": config["api_key"]}
    if config["base_url"]:
        kwargs["base_url"] = config["base_url"]
    return LLM(**kwargs)


def _retrieve_excerpts(query: str, top_k: int = 4) -> str:
    from embeddings.local_models import BGEEmbedder
    from rag.hybrid_search import hybrid_search
    from rag.reranker import rerank_contexts
    from rag.store import get_rag_store

    store = get_rag_store()
    if store.chunk_count == 0:
        return "No documents indexed."
    vector = BGEEmbedder().embed([query], is_query=True)[0]
    hits = hybrid_search(store, query, vector, top_k=top_k * 2)
    contexts = rerank_contexts(query, hits, top_k=top_k)
    if not contexts:
        return "No relevant chunks found."
    return "\n\n".join(f"({c.chunk.document_name}) {c.chunk.text[:500]}" for c in contexts)


def _task_output_text(task) -> Any:
    output = getattr(task, "output", None)
    if output is None:
        return None
    return getattr(output, "raw", str(output))


def run_crewai_demo(query: str) -> Dict[str, Any]:
    """Run a small sequential Crew over the 5 roles for one query. Degrades to a
    clear error dict (never raises) if crewai isn't installed or no LLM key is set."""
    try:
        from crewai import Agent, Crew, Process, Task
    except ImportError as exc:
        return {"error": f"CrewAI is not installed: {exc}"}

    try:
        llm = _build_llm()
    except Exception as exc:
        return {"error": str(exc)}

    from guardrails.detector import check_input_safety, check_output_safety

    is_safe, reason, sanitized_query = check_input_safety(query)
    if not is_safe:
        return {"blocked": True, "reason": reason}

    excerpts = _retrieve_excerpts(sanitized_query)

    researcher = Agent(
        role="Researcher",
        goal="Turn the user's question into a clear, standalone research query.",
        backstory="You plan what needs to be looked up before retrieval happens.",
        llm=llm,
        verbose=False,
    )
    retriever = Agent(
        role="Retriever",
        goal="Present the most relevant document excerpts for the research query.",
        backstory="You search the indexed document store and return raw excerpts.",
        llm=llm,
        verbose=False,
    )
    summarizer = Agent(
        role="Summarizer",
        goal="Answer the question using only the retrieved excerpts.",
        backstory="You write concise, context-bound answers.",
        llm=llm,
        verbose=False,
    )
    validator = Agent(
        role="Validator",
        goal="Check whether the answer is actually supported by the excerpts.",
        backstory="You are a skeptical fact-checker who flags unsupported claims.",
        llm=llm,
        verbose=False,
    )
    security_officer = Agent(
        role="SecurityOfficer",
        goal="Confirm the final answer contains no PII, secrets, or unsafe content.",
        backstory="You are the last line of defense before an answer reaches the user.",
        llm=llm,
        verbose=False,
    )

    research_task = Task(
        description=f"Rewrite this question into one clear standalone research query: {sanitized_query}",
        expected_output="A single rewritten question, nothing else.",
        agent=researcher,
    )
    retrieval_task = Task(
        description=(
            "These are the retrieved excerpts for the research query:\n\n"
            f"{excerpts}\n\nReturn them verbatim so the summarizer can use them."
        ),
        expected_output="The retrieved excerpts, verbatim.",
        agent=retriever,
        context=[research_task],
    )
    summarize_task = Task(
        description=f"Using only the excerpts from the previous task, answer: {sanitized_query}",
        expected_output="A concise, context-bound answer.",
        agent=summarizer,
        context=[retrieval_task],
    )
    validate_task = Task(
        description=(
            "Review the previous answer against the retrieved excerpts. State SUPPORTED or "
            "UNSUPPORTED and give a one-line justification."
        ),
        expected_output="A verdict (SUPPORTED or UNSUPPORTED) and a one-line justification.",
        agent=validator,
        context=[summarize_task, retrieval_task],
    )
    security_task = Task(
        description=(
            "Review the final answer for PII, secrets, or unsafe content. Report SAFE or UNSAFE, "
            "then repeat the final answer text."
        ),
        expected_output="SAFE or UNSAFE, followed by the final answer text.",
        agent=security_officer,
        context=[summarize_task],
    )

    crew = Crew(
        agents=[researcher, retriever, summarizer, validator, security_officer],
        tasks=[research_task, retrieval_task, summarize_task, validate_task, security_task],
        process=Process.sequential,
        verbose=False,
    )

    try:
        crew_result = crew.kickoff()
    except Exception as exc:
        return {"error": f"CrewAI execution failed: {type(exc).__name__}: {exc}"}

    final_text = str(crew_result)
    is_output_safe, out_reason, sanitized_answer = check_output_safety(final_text)

    return {
        "query": query,
        "tasks": [{"agent": t.agent.role, "output": _task_output_text(t)} for t in crew.tasks],
        "final_answer": sanitized_answer,
        "output_blocked": not is_output_safe,
        "output_block_reason": out_reason,
    }


if __name__ == "__main__":
    print(json.dumps(run_crewai_demo("What are the main topics in the indexed documents?"), indent=2))
