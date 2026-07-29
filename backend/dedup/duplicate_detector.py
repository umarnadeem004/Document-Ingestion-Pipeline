"""
Duplicate Document Detection module.

Maintains a persistent registry (JSON-backed) of previously ingested
documents and detects three kinds of duplicates:

1. Exact file duplicate  -> identical raw file bytes (SHA-256 file hash)
2. Exact content duplicate -> identical normalized text content (SHA-256 content hash)
3. Near-duplicate -> highly similar text content, detected via TF-IDF
   cosine similarity and 5-gram Jaccard/MinHash-style shingling, useful for
   catching re-formatted/re-exported versions of the same document.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
from preprocessing.stopwords import detect_script_stopwords

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "storage", "db", "document_registry.json")
_lock = threading.Lock()

NEAR_DUPLICATE_THRESHOLD = 0.90


@dataclass
class DuplicateCheckResult:
    is_duplicate: bool
    duplicate_type: Optional[str]  # "exact_file" | "exact_content" | "near_duplicate" | None
    similarity_score: float
    matched_document_id: Optional[str]
    matched_document_name: Optional[str]


def _load_registry() -> List[dict]:
    if not os.path.exists(DB_PATH):
        return []
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def _save_registry(registry: List[dict]) -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def _shingles(text: str, n: int = 5) -> set:
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def _jaccard_similarity(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def check_duplicate(
    document_id: str,
    document_name: str,
    file_hash: str,
    content_hash: str,
    cleaned_text: str,
) -> DuplicateCheckResult:
    with _lock:
        registry = _load_registry()

        # 1. Exact file match
        for doc in registry:
            if doc["file_hash"] == file_hash:
                return DuplicateCheckResult(
                    is_duplicate=True,
                    duplicate_type="exact_file",
                    similarity_score=1.0,
                    matched_document_id=doc["document_id"],
                    matched_document_name=doc["document_name"],
                )

        # 2. Exact content match (same text, different file encoding/format)
        for doc in registry:
            if doc["content_hash"] == content_hash:
                return DuplicateCheckResult(
                    is_duplicate=True,
                    duplicate_type="exact_content",
                    similarity_score=1.0,
                    matched_document_id=doc["document_id"],
                    matched_document_name=doc["document_name"],
                )

        # 3. Near-duplicate detection via TF-IDF cosine similarity + shingling
        if registry and cleaned_text.strip():
            corpus_texts = [doc["text_sample"] for doc in registry if doc.get("text_sample")]
            if corpus_texts:
                try:
                    stop_words = detect_script_stopwords(cleaned_text)
                    vectorizer = TfidfVectorizer(stop_words=stop_words).fit(corpus_texts + [cleaned_text])
                    vectors = vectorizer.transform(corpus_texts + [cleaned_text])
                    new_vec = vectors[-1]
                    existing_vecs = vectors[:-1]
                    sims = cosine_similarity(new_vec, existing_vecs)[0]

                    best_idx = sims.argmax()
                    best_score = float(sims[best_idx])

                    matched_doc = [d for d in registry if d.get("text_sample")][best_idx]
                    jaccard = _jaccard_similarity(
                        _shingles(cleaned_text), _shingles(matched_doc["text_sample"])
                    )
                    combined_score = (best_score + jaccard) / 2

                    if (
                        best_score >= NEAR_DUPLICATE_THRESHOLD
                        and jaccard >= NEAR_DUPLICATE_THRESHOLD
                        and len(cleaned_text.split()) >= 40
                    ):
                        return DuplicateCheckResult(
                            is_duplicate=True,
                            duplicate_type="near_duplicate",
                            similarity_score=round(combined_score, 4),
                            matched_document_id=matched_doc["document_id"],
                            matched_document_name=matched_doc["document_name"],
                        )
                except ValueError:
                    pass

        return DuplicateCheckResult(
            is_duplicate=False,
            duplicate_type=None,
            similarity_score=0.0,
            matched_document_id=None,
            matched_document_name=None,
        )


def register_document(
    document_id: str,
    document_name: str,
    file_hash: str,
    content_hash: str,
    cleaned_text: str,
    stored_path: Optional[str] = None,
) -> None:
    with _lock:
        registry = _load_registry()
        entry = {
            "document_id": document_id,
            "document_name": document_name,
            "file_hash": file_hash,
            "content_hash": content_hash,
            "text_sample": cleaned_text[:3000],
        }
        if stored_path:
            entry["stored_path"] = stored_path
        registry.append(entry)
        _save_registry(registry)


def delete_document(document_id: str) -> Tuple[bool, Optional[str]]:
    """
    Remove a document from the registry by ID.

    Returns:
        (found, stored_path) — found is False if the id was not in the registry.
        stored_path may be None even when found=True (legacy entries / no file).
    """
    with _lock:
        registry = _load_registry()
        stored_path = None
        found = False
        new_registry = []
        for doc in registry:
            if doc["document_id"] == document_id:
                found = True
                stored_path = doc.get("stored_path")
            else:
                new_registry.append(doc)
        if not found:
            return False, None
        _save_registry(new_registry)
        return True, stored_path


def list_registered_documents() -> List[dict]:
    registry = _load_registry()
    return [{"document_id": d["document_id"], "document_name": d["document_name"]} for d in registry]


def clear_registry() -> None:
    with _lock:
        _save_registry([])
