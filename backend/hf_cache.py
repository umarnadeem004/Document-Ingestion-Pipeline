"""Point Hugging Face / sentence-transformers caches at E: (or HF_HOME if already set).

Keeps large model downloads off the C: drive. Import this module before any
transformers / sentence_transformers imports.
"""
from __future__ import annotations

import os

# Default Windows cache location used when HF_HOME is not already set.
DEFAULT_HF_HOME = r"E:\hf-cache\huggingface"


def configure_hf_cache(hf_home: str | None = None) -> str:
    """
    Ensure HF_HOME (and related vars) point at the external cache.
    Returns the resolved HF_HOME path.
    """
    resolved = (
        hf_home
        or os.environ.get("HF_HOME")
        or (DEFAULT_HF_HOME if os.path.isdir(DEFAULT_HF_HOME) else None)
    )
    if not resolved:
        return os.environ.get("HF_HOME", "")

    os.environ["HF_HOME"] = resolved
    hub = os.path.join(resolved, "hub")
    # Explicit hub path helps older huggingface_hub / transformers builds.
    os.environ.setdefault("HF_HUB_CACHE", hub)
    os.environ.setdefault("TRANSFORMERS_CACHE", hub)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", resolved)
    return resolved


# Apply on import so any process that loads this module gets the correct path.
configure_hf_cache()


def configure_tesseract() -> None:
    """Add Tesseract-OCR to PATH on Windows if not already present."""
    import sys
    if sys.platform != "win32":
        return
    tess_default = r"C:\Program Files\Tesseract-OCR"
    current_path = os.environ.get("PATH", "")
    if tess_default.lower() not in current_path.lower():
        os.environ["PATH"] = tess_default + os.pathsep + current_path


configure_tesseract()
