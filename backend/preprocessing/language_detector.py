"""
Language detection module using langdetect (port of Google's language-detection library).
"""
from __future__ import annotations

from langdetect import detect_langs, DetectorFactory, LangDetectException

# Make detection deterministic
DetectorFactory.seed = 42

LANGUAGE_NAMES = {
    "en": "English", "ur": "Urdu", "ar": "Arabic", "fr": "French", "de": "German",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "zh-cn": "Chinese (Simplified)",
    "ru": "Russian", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "tr": "Turkish",
    "nl": "Dutch", "pl": "Polish", "fa": "Persian",
}


def detect_language(text: str) -> dict:
    """Returns a dict with detected language code, human-readable name and confidence."""
    sample = (text or "").strip()
    if len(sample) < 10:
        return {"language_code": "unknown", "language_name": "Unknown", "confidence": 0.0}

    try:
        candidates = detect_langs(sample[:5000])
        top = candidates[0]
        code = top.lang
        return {
            "language_code": code,
            "language_name": LANGUAGE_NAMES.get(code, code.upper()),
            "confidence": round(float(top.prob), 4),
        }
    except LangDetectException:
        return {"language_code": "unknown", "language_name": "Unknown", "confidence": 0.0}
