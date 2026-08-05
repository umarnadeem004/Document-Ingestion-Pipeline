"""Standalone AutoGen demo — two AssistantAgents (autogen-agentchat, Microsoft's
current AutoGen package) having an actual multi-turn conversation to double-check
a deliberately borderline answer, instead of one call each. Reuses the same
validation/security logic as the LangGraph pipeline (agents/validation_logic.py,
guardrails/detector.py).

Note: the classic `pyautogen`/`ag2` package names from the original AutoGen fork
saga now point elsewhere - `pyautogen` is a Microsoft-owned proxy for
`autogen-agentchat`, and `ag2` on PyPI is an unrelated project - so this demo
targets `autogen-agentchat` + `autogen-ext[openai]` directly, which is the
actively maintained package that actually ships today.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict


def _build_model_client():
    from .llm_config import get_agent_llm_config

    config = get_agent_llm_config()
    if config is None:
        raise RuntimeError("No LLM API key configured (GROQ_API_KEY / OPENAI_API_KEY / XAI_API_KEY).")

    from autogen_ext.models.openai import OpenAIChatCompletionClient

    kwargs: Dict[str, Any] = {"model": config["model"], "api_key": config["api_key"]}
    if config["base_url"]:
        kwargs["base_url"] = config["base_url"]
    if config["provider"] != "openai":
        # Non-OpenAI models (Groq/xAI) aren't in autogen-ext's built-in OpenAI
        # model registry, so their capabilities must be declared explicitly.
        kwargs["model_info"] = {
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": False,
        }
    return OpenAIChatCompletionClient(**kwargs)


async def _run_conversation(model_client, opening_message: str):
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination
    from autogen_agentchat.teams import RoundRobinGroupChat

    validator_agent = AssistantAgent(
        name="validator_agent",
        model_client=model_client,
        system_message=(
            "You are a validation agent. You receive a draft answer, a support score, and a "
            "list of unsupported claims. Explain to the security agent what needs scrutiny, "
            "then ask it to confirm whether the answer is safe to release. Keep replies short."
        ),
    )
    security_agent = AssistantAgent(
        name="security_agent",
        model_client=model_client,
        system_message=(
            "You are a security agent. You receive concerns from the validator about a draft "
            "answer. Decide whether it is safe to release given any PII or unsupported claims "
            "raised, propose a corrected/redacted version if needed, and end your final message "
            "with the single word SAFE or UNSAFE. Keep replies short."
        ),
    )

    team = RoundRobinGroupChat(
        [validator_agent, security_agent],
        termination_condition=MaxMessageTermination(4),
    )
    try:
        return await team.run(task=opening_message)
    finally:
        await model_client.close()


def run_autogen_demo(query: str) -> Dict[str, Any]:
    """Seed a deliberately borderline answer (an unsupported claim plus a stray
    PII-looking string) and have a Validator agent and a Security agent converse
    about it. Degrades to a clear error dict (never raises) if autogen-agentchat
    isn't installed."""
    try:
        import autogen_agentchat  # noqa: F401
    except ImportError as exc:
        return {"error": f"AutoGen (autogen-agentchat) is not installed: {exc}"}

    try:
        model_client = _build_model_client()
    except Exception as exc:
        return {"error": str(exc)}

    from guardrails.detector import check_output_safety
    from rag.models import ChunkRecord, RetrievedChunk

    from .validation_logic import score_answer_support

    # A synthetic borderline answer: one claim with no supporting context, plus PII,
    # so the two agents have something real to disagree about.
    fake_context = RetrievedChunk(
        chunk=ChunkRecord(
            chunk_id="demo-1",
            document_id="demo-doc",
            document_name="demo.txt",
            text="The company was founded in 2010 and focuses on document processing.",
        ),
        score=1.0,
    )
    borderline_answer = (
        f"Regarding '{query}': the company was founded in 2010, its revenue last year was "
        "exactly $42 million, and you can reach support at test@example.com."
    )

    validation_result = score_answer_support(query, borderline_answer, [fake_context], use_llm=False)
    is_safe, reason, sanitized = check_output_safety(borderline_answer)

    opening_message = (
        f"Draft answer: {borderline_answer}\n"
        f"Validation score: {validation_result.score:.2f} (passed={validation_result.passed})\n"
        f"Unsupported claims: {validation_result.unsupported_claims}\n"
        f"Output guardrail: safe={is_safe}, reason={reason or 'none'}\n"
        "Please discuss and reach a verdict."
    )

    try:
        result = asyncio.run(_run_conversation(model_client, opening_message))
    except Exception as exc:
        return {"error": f"AutoGen conversation failed: {type(exc).__name__}: {exc}"}

    transcript = [
        {"sender": getattr(m, "source", None), "content": getattr(m, "content", str(m))}
        for m in result.messages
    ]

    return {
        "query": query,
        "draft_answer": borderline_answer,
        "validation": validation_result.to_dict(),
        "output_guardrail": {"safe": is_safe, "reason": reason, "sanitized_answer": sanitized},
        "conversation": transcript,
    }


if __name__ == "__main__":
    print(json.dumps(run_autogen_demo("What is the company's revenue?"), indent=2))
