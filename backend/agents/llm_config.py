"""Resolves the same LLM provider/credentials rag/llm_client.py uses, in a shape
CrewAI and AutoGen (which don't take a pre-built OpenAI client object) can consume.
Keeping this in one place means the LangGraph nodes and both framework demos all
point at the same Groq/xAI/OpenAI account instead of each demo silently defaulting
to OpenAI on its own.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

# litellm (used internally by CrewAI) needs an explicit provider prefix on the
# model string to route requests. Counterintuitively, litellm's dedicated
# "groq/" provider path injects a prompt-caching hint (cache_breakpoint) that
# Groq's real API rejects (verified live) - routing through the generic
# "openai/" path + an explicit base_url avoids that provider-specific quirk
# entirely, for any OpenAI-compatible endpoint (Groq, xAI, ...).
_LITELLM_PREFIX = {"groq": "openai/", "xai": "openai/", "openai": ""}


def get_agent_llm_config() -> Optional[Dict[str, Any]]:
    """Return {provider, model, api_key, base_url, litellm_model} or None if no LLM key is set."""
    from rag.llm_client import get_llm_client

    client, model, provider = get_llm_client()
    if client is None:
        return None

    api_key = getattr(client, "api_key", None)
    base_url = getattr(client, "base_url", None)
    base_url = str(base_url) if base_url else None

    return {
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "litellm_model": f"{_LITELLM_PREFIX.get(provider, '')}{model}",
    }
