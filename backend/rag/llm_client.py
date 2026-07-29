"""Shared OpenAI-compatible LLM client (Groq / OpenAI / xAI)."""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple


def llm_configured() -> bool:
    return bool(
        os.environ.get("GROQ_API_KEY")
        or os.environ.get("GROK_API_KEY")
        or os.environ.get("XAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )


def get_llm_client() -> Tuple[Optional[Any], Optional[str], Optional[str]]:
    """
    Return (client, model, provider_label) or (None, None, None) if no key.

    Preference: GROQ_API_KEY / GROK_API_KEY (Groq) → XAI_API_KEY → OPENAI_API_KEY.
    Note: keys starting with gsk_ are Groq, not xAI Grok.
    """
    groq_key = os.environ.get("GROQ_API_KEY") or os.environ.get("GROK_API_KEY")
    xai_key = os.environ.get("XAI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    try:
        from openai import OpenAI
    except ImportError:
        return None, None, None

    if groq_key:
        model = os.environ.get("RAG_LLM_MODEL") or "llama-3.3-70b-versatile"
        # Default example in .env.example is gpt-4o-mini — remap if still set.
        if model.startswith("gpt-"):
            model = "llama-3.3-70b-versatile"
        client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
        return client, model, "groq"

    if xai_key:
        model = os.environ.get("RAG_LLM_MODEL") or "grok-2-latest"
        if model.startswith("gpt-") or "llama" in model:
            model = "grok-2-latest"
        client = OpenAI(api_key=xai_key, base_url="https://api.x.ai/v1")
        return client, model, "xai"

    if openai_key:
        model = os.environ.get("RAG_LLM_MODEL") or "gpt-4o-mini"
        client = OpenAI(api_key=openai_key)
        return client, model, "openai"

    return None, None, None
