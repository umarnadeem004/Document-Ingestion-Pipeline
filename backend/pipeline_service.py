"""
Core document ingestion pipeline (extract → clean → metadata → dedup → chunk).

Kept separate from the FastAPI app so RAG indexing and other modules can import
process_document without circular imports.
"""
from __future__ import annotations

import os
import time
import uuid
from typing import List, Optional

from extractors import (
    extract_pdf_text,
    extract_scanned_pdf_text, extract_image_text,
    extract_docx_text,
    extract_html_text,
)
from preprocessing import clean_text, build_metadata
from dedup import check_duplicate, register_document
from chunking import chunk_fixed_size, chunk_recursive, chunk_semantic

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
VALID_CHUNK_STRATEGIES = {"fixed_size", "recursive", "semantic"}
MAX_FILE_SIZE_MB = 50
UPLOADS_DIR = os.path.join(os.path.dirname(__file__), "storage", "uploads")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "storage", "processed")



def save_upload(document_id: str, filename: str, file_bytes: bytes) -> str:
    """Persist uploaded bytes under storage/uploads/ and return the path."""
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    safe_name = os.path.basename(filename).replace("/", "_").replace("\\", "_")
    stored_name = f"{document_id}_{safe_name}"
    stored_path = os.path.join(UPLOADS_DIR, stored_name)
    with open(stored_path, "wb") as fp:
        fp.write(file_bytes)
    return stored_path


def detect_file_type(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    return ext.lstrip(".")


def validate_chunk_strategies(strategies: Optional[List[str]]) -> List[str]:
    """Return strategies to run, or raise ValueError for unknown names."""
    if not strategies:
        return ["fixed_size", "recursive", "semantic"]
    unknown = [s for s in strategies if s not in VALID_CHUNK_STRATEGIES]
    if unknown:
        raise ValueError(
            f"Unknown chunking strateg{'y' if len(unknown) == 1 else 'ies'}: "
            f"{', '.join(unknown)}. Supported: {sorted(VALID_CHUNK_STRATEGIES)}"
        )
    return strategies


def process_document(
    filename: str,
    file_bytes: bytes,
    chunking_strategies: Optional[List[str]] = None,
    document_id: Optional[str] = None,
    save_file: bool = True,
) -> dict:
    """Runs the full ingestion pipeline for a single document and returns a result dict."""
    start_time = time.perf_counter()
    if not filename:
        raise ValueError("Filename is required")
    ext = os.path.splitext(filename)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File exceeds max size of {MAX_FILE_SIZE_MB}MB")

    num_pages = None
    extraction_engine = None
    is_scanned = False
    ocr_confidence = None
    extra_meta = {}

    # ---- 1. Extraction (format-aware routing) ----
    if ext == ".pdf":
        pdf_result = extract_pdf_text(file_bytes)
        if pdf_result.needs_ocr:
            ocr_result = extract_scanned_pdf_text(file_bytes)
            raw_text = ocr_result.text
            num_pages = ocr_result.num_pages
            extraction_engine = ocr_result.engine_used
            is_scanned = True
            ocr_confidence = ocr_result.avg_confidence
        else:
            raw_text = pdf_result.text
            num_pages = pdf_result.num_pages
            extraction_engine = pdf_result.engine_used
            is_scanned = False

    elif ext == ".docx":
        docx_result = extract_docx_text(file_bytes)
        raw_text = docx_result.text
        extraction_engine = "python-docx"
        extra_meta["num_paragraphs"] = docx_result.num_paragraphs
        extra_meta["num_tables"] = docx_result.num_tables
        extra_meta["headings"] = docx_result.headings[:20]

    elif ext in (".html", ".htm"):
        html_result = extract_html_text(file_bytes)
        raw_text = html_result.text
        extraction_engine = "beautifulsoup"
        extra_meta["page_title"] = html_result.title
        extra_meta["headings"] = html_result.headings[:20]
        extra_meta["links_count"] = html_result.links_count

    elif ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        raw_text = extract_image_text(file_bytes)
        extraction_engine = "tesseract-ocr"
        is_scanned = True

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if not (raw_text or "").strip():
        raise ValueError(
            f"No text could be extracted from {filename}. "
            "The file may be empty, image-only without OCR support, or use an unsupported encoding."
        )

    extraction_time = time.perf_counter() - start_time

    # ---- 2. Cleaning ----
    t0 = time.perf_counter()
    cleaned = clean_text(raw_text)
    cleaning_time = time.perf_counter() - t0

    if not cleaned.strip():
        raise ValueError(
            f"Text was extracted from {filename} but became empty after cleaning."
        )

    # ---- 3. Metadata extraction (incl. language detection) ----
    t0 = time.perf_counter()
    document_id = document_id or str(uuid.uuid4())
    metadata = build_metadata(
        filename=filename,
        file_type=ext.lstrip("."),
        file_size_bytes=len(file_bytes),
        cleaned_text=cleaned,
        raw_file_bytes=file_bytes,
        num_pages=num_pages,
        extraction_engine=extraction_engine,
        is_scanned=is_scanned,
        ocr_confidence=ocr_confidence,
        extra=extra_meta,
    )
    metadata["document_id"] = document_id
    metadata_time = time.perf_counter() - t0

    stored_path = None
    if save_file:
        stored_path = save_upload(document_id, filename, file_bytes)

    # ---- 4. Duplicate detection ----
    t0 = time.perf_counter()
    dup_result = check_duplicate(
        document_id=document_id,
        document_name=filename,
        file_hash=metadata["file_hash"],
        content_hash=metadata["content_hash"],
        cleaned_text=cleaned,
    )
    dedup_time = time.perf_counter() - t0

    duplicate_info = {
        "is_duplicate": dup_result.is_duplicate,
        "duplicate_type": dup_result.duplicate_type,
        "similarity_score": dup_result.similarity_score,
        "matched_document_id": dup_result.matched_document_id,
        "matched_document_name": dup_result.matched_document_name,
    }

    if not dup_result.is_duplicate:
        register_document(
            document_id=document_id,
            document_name=filename,
            file_hash=metadata["file_hash"],
            content_hash=metadata["content_hash"],
            cleaned_text=cleaned,
            stored_path=stored_path,
        )

    # ---- 5. Chunking ----
    strategies_to_run = validate_chunk_strategies(chunking_strategies)
    chunking_results = {}
    chunking_timings = {}

    strategy_fns = {
        "fixed_size": lambda t: chunk_fixed_size(t, chunk_size_words=200, overlap_words=30),
        "recursive": lambda t: chunk_recursive(t, target_chunk_size_words=200, max_chunk_size_words=300),
        "semantic": lambda t: chunk_semantic(t, min_chunk_size_words=60, max_chunk_size_words=300),
    }

    for strategy in strategies_to_run:
        t0 = time.perf_counter()
        chunks = strategy_fns[strategy](cleaned)
        elapsed = time.perf_counter() - t0
        chunking_timings[strategy] = round(elapsed, 4)
        chunking_results[strategy] = [c.to_dict() for c in chunks]

    total_time = time.perf_counter() - start_time

    res_dict = {
        "document_id": document_id,
        "filename": filename,
        "extracted_text": cleaned,
        "raw_text_preview": raw_text[:500],
        "metadata": metadata,
        "duplicate_check": duplicate_info,
        "chunks": chunking_results,
        "stored_path": stored_path,
        "timings_seconds": {
            "extraction": round(extraction_time, 4),
            "cleaning": round(cleaning_time, 4),
            "metadata": round(metadata_time, 4),
            "deduplication": round(dedup_time, 4),
            "chunking": chunking_timings,
            "total": round(total_time, 4),
        },
    }

    if save_file:
        import json
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        processed_path = os.path.join(PROCESSED_DIR, f"{document_id}.json")
        with open(processed_path, "w", encoding="utf-8") as fp:
            json.dump(res_dict, fp, indent=2, ensure_ascii=False)

    return res_dict
