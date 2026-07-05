"""
Metadata extraction module.

Aggregates document-level metadata: filename, file type, size, page count,
word/char/sentence counts, detected language, extraction engine used, and
a content hash (for duplicate detection downstream).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Optional

from .cleaner import compute_word_count, compute_char_count, compute_sentence_count
from .language_detector import detect_language


def compute_content_hash(text: str) -> str:
    """SHA-256 hash of normalized text content, used for exact duplicate detection."""
    normalized = " ".join((text or "").split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_file_hash(file_bytes: bytes) -> str:
    """SHA-256 hash of raw file bytes, used for exact file duplicate detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def build_metadata(
    filename: str,
    file_type: str,
    file_size_bytes: int,
    cleaned_text: str,
    raw_file_bytes: bytes,
    num_pages: Optional[int] = None,
    extraction_engine: Optional[str] = None,
    is_scanned: Optional[bool] = None,
    ocr_confidence: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    lang = detect_language(cleaned_text)

    metadata = {
        "document_name": filename,
        "file_type": file_type,
        "file_size_bytes": file_size_bytes,
        "file_size_kb": round(file_size_bytes / 1024, 2),
        "num_pages": num_pages,
        "word_count": compute_word_count(cleaned_text),
        "char_count": compute_char_count(cleaned_text),
        "sentence_count": compute_sentence_count(cleaned_text),
        "language_code": lang["language_code"],
        "language_name": lang["language_name"],
        "language_confidence": lang["confidence"],
        "extraction_engine": extraction_engine,
        "is_scanned_document": is_scanned,
        "ocr_confidence": ocr_confidence,
        "content_hash": compute_content_hash(cleaned_text),
        "file_hash": compute_file_hash(raw_file_bytes),
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }

    if extra:
        metadata.update(extra)

    return metadata
