"""
Document Ingestion Pipeline - FastAPI application.

Exposes a Document Upload API that accepts one or more documents
(PDF, DOCX, HTML, or scanned/image-based PDFs requiring OCR), runs them
through the full pipeline (extraction -> cleaning -> language detection ->
metadata extraction -> duplicate detection -> chunking with 3 strategies)
and returns extracted text, metadata, and generated chunks as JSON.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
import threading
from typing import List, Optional

# Use E: Hugging Face cache before any model libraries are imported.
sys.path.insert(0, os.path.dirname(__file__))
import hf_cache  # noqa: F401

from fastapi import BackgroundTasks, FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from extractors import (
    extract_pdf_text, is_scanned_pdf,
    extract_scanned_pdf_text, extract_image_text,
    extract_docx_text,
    extract_html_text,
)
from preprocessing import clean_text, build_metadata
from dedup import check_duplicate, register_document, delete_document, list_registered_documents, clear_registry
from chunking import chunk_fixed_size, chunk_recursive, chunk_semantic
from rag import (
    get_rag_store,
    index_upload_result,
    index_from_registry,
    run_rag_query,
    run_evaluation,
    RESULTS_PATH as RAG_EVAL_RESULTS_PATH,
)

app = FastAPI(
    title="Document Ingestion Pipeline",
    description="Multi-format document ingestion pipeline for RAG / semantic search / QA systems.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
MAX_FILE_SIZE_MB = 50
UPLOADS_DIR = os.path.join(os.path.dirname(__file__), "storage", "uploads")


def _save_upload(document_id: str, filename: str, file_bytes: bytes) -> str:
    """Persist uploaded bytes under storage/uploads/ and return the path."""
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    safe_name = os.path.basename(filename).replace("/", "_").replace("\\", "_")
    stored_name = f"{document_id}_{safe_name}"
    stored_path = os.path.join(UPLOADS_DIR, stored_name)
    with open(stored_path, "wb") as fp:
        fp.write(file_bytes)
    return stored_path


# --------------------------------------------------------------------------
# Core pipeline logic (shared by /upload and the benchmark runner)
# --------------------------------------------------------------------------

def detect_file_type(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    return ext.lstrip(".")


def process_document(
    filename: str,
    file_bytes: bytes,
    chunking_strategies: Optional[List[str]] = None,
    document_id: Optional[str] = None,
    save_file: bool = True,
) -> dict:
    """Runs the full ingestion pipeline for a single document and returns a result dict."""
    start_time = time.perf_counter()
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
        stored_path = _save_upload(document_id, filename, file_bytes)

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

    # ---- 5. Chunking (all 3 strategies, or a requested subset) ----
    strategies_to_run = chunking_strategies or ["fixed_size", "recursive", "semantic"]
    chunking_results = {}
    chunking_timings = {}

    strategy_fns = {
        "fixed_size": lambda t: chunk_fixed_size(t, chunk_size_words=200, overlap_words=30),
        "recursive": lambda t: chunk_recursive(t, target_chunk_size_words=200, max_chunk_size_words=300),
        "semantic": lambda t: chunk_semantic(t, min_chunk_size_words=60, max_chunk_size_words=300),
    }

    for strategy in strategies_to_run:
        if strategy not in strategy_fns:
            continue
        t0 = time.perf_counter()
        chunks = strategy_fns[strategy](cleaned)
        elapsed = time.perf_counter() - t0
        chunking_timings[strategy] = round(elapsed, 4)
        chunking_results[strategy] = [c.to_dict() for c in chunks]

    total_time = time.perf_counter() - start_time

    return {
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


# --------------------------------------------------------------------------
# API Schemas
# --------------------------------------------------------------------------

class DocumentListItem(BaseModel):
    document_id: str
    document_name: str


class RAGIndexRequest(BaseModel):
    document_id: str


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = 5
    retrieve_k: int = 12
    use_query_rewrite: bool = True
    use_multi_query: bool = True
    use_hybrid_search: bool = True
    use_reranking: bool = True
    use_graph_rag: bool = False
    generate_answer: bool = True
    use_llm: bool = True


class RAGEvalRequest(BaseModel):
    use_graph_rag: bool = False
    top_k: int = 5


# --------------------------------------------------------------------------
# API Endpoints
# --------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "Document Ingestion Pipeline"}


@app.post("/api/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    strategies: Optional[str] = Query(
        default=None,
        description="Comma-separated list of chunking strategies to run: fixed_size,recursive,semantic. Defaults to all three.",
    ),
    index_rag: bool = Query(
        default=True,
        description="Automatically index non-duplicate documents into the RAG store.",
    ),
):
    """
    Upload one or more documents for full pipeline processing.
    Supports PDF, DOCX, HTML, and image/scanned-PDF (OCR) inputs.
    Returns extracted text, metadata, duplicate-check result, and chunks
    for each requested chunking strategy, per file.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    strategy_list = None
    if strategies:
        strategy_list = [s.strip() for s in strategies.split(",") if s.strip()]

    results = []
    errors = []

    for f in files:
        try:
            file_bytes = await f.read()
            if len(file_bytes) == 0:
                errors.append({"filename": f.filename, "error": "Empty file"})
                continue
            result = process_document(f.filename, file_bytes, chunking_strategies=strategy_list)
            if index_rag and not result.get("duplicate_check", {}).get("is_duplicate"):
                try:
                    rag_index = index_upload_result(result)
                    result["rag_index"] = rag_index
                except Exception as rag_err:
                    result["rag_index"] = {"error": str(rag_err)}
            results.append(result)
        except Exception as e:
            errors.append({"filename": f.filename, "error": str(e)})

    return {
        "processed_count": len(results),
        "error_count": len(errors),
        "results": results,
        "errors": errors,
    }


@app.get("/api/documents")
def get_registered_documents():
    """Returns all documents currently registered in the deduplication store."""
    return {"documents": list_registered_documents()}


@app.delete("/api/documents")
def clear_documents():
    """Clears the deduplication registry (useful for demos/testing)."""
    clear_registry()
    return {"status": "cleared"}


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: str):
    """Remove a single document from the registry and delete its stored upload file."""
    stored_path = delete_document(document_id)
    if stored_path is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found in registry")

    file_removed = False
    if stored_path and os.path.isfile(stored_path):
        try:
            os.remove(stored_path)
            file_removed = True
        except OSError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Removed from registry but failed to delete file: {e}",
            )

    return {
        "status": "deleted",
        "document_id": document_id,
        "file_removed": file_removed,
    }


@app.get("/api/benchmark/report")
def get_benchmark_report():
    """Returns the latest chunking-strategy benchmark report JSON."""
    report_path = os.path.join(os.path.dirname(__file__), "benchmark", "benchmark_results.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="No benchmark report found. Run benchmark_runner.py first.")
    import json
    with open(report_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


@app.get("/api/benchmark/embedding-report")
def get_embedding_benchmark_report():
    """Returns the latest embedding × vector-DB benchmark report JSON."""
    report_path = os.path.join(os.path.dirname(__file__), "benchmark", "embedding_benchmark_results.json")
    if not os.path.exists(report_path):
        raise HTTPException(
            status_code=404,
            detail="No embedding benchmark report found. Run embedding_benchmark_runner.py first.",
        )
    import json
    with open(report_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


# --------------------------------------------------------------------------
# Advanced RAG API
# --------------------------------------------------------------------------

_rag_index_lock = threading.Lock()
_rag_index_status = {
    "running": False,
    "total": 0,
    "completed": 0,
    "indexed_count": 0,
    "error_count": 0,
    "errors": [],
    "started_at": None,
    "finished_at": None,
}


def _run_rag_index_all() -> None:
    global _rag_index_status
    docs = list_registered_documents()
    with _rag_index_lock:
        _rag_index_status.update({
            "running": True,
            "total": len(docs),
            "completed": 0,
            "indexed_count": 0,
            "error_count": 0,
            "errors": [],
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "finished_at": None,
        })

    indexed_count = 0
    error_count = 0
    errors = []
    for i, doc in enumerate(docs, start=1):
        try:
            index_from_registry(doc["document_id"])
            indexed_count += 1
        except Exception as e:
            error_count += 1
            errors.append({"document_id": doc["document_id"], "error": str(e)})
        with _rag_index_lock:
            _rag_index_status.update({
                "completed": i,
                "indexed_count": indexed_count,
                "error_count": error_count,
                "errors": errors[-5:],
            })

    with _rag_index_lock:
        _rag_index_status.update({
            "running": False,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })


@app.get("/api/rag/stats")
def rag_stats():
    """Return RAG index statistics."""
    return get_rag_store().stats()


@app.post("/api/rag/index")
def rag_index_document(body: RAGIndexRequest):
    """Index a previously uploaded document into the RAG store by document_id."""
    try:
        return index_from_registry(body.document_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/rag/index/all")
def rag_index_all(background_tasks: BackgroundTasks):
    """Index every document in the dedup registry (runs in background)."""
    with _rag_index_lock:
        if _rag_index_status["running"]:
            return {
                "status": "already_running",
                "message": "Indexing is already in progress.",
                **_rag_index_status,
            }

    docs = list_registered_documents()
    if not docs:
        return {"status": "no_documents", "message": "No documents in registry to index."}

    background_tasks.add_task(_run_rag_index_all)
    return {
        "status": "started",
        "message": f"Indexing {len(docs)} documents in the background. Poll /api/rag/index/status for progress.",
        "document_count": len(docs),
    }


@app.get("/api/rag/index/status")
def rag_index_status():
    """Return background RAG indexing progress."""
    with _rag_index_lock:
        return dict(_rag_index_status)


@app.post("/api/rag/query")
def rag_query(body: RAGQueryRequest):
    """
    End-to-end Advanced RAG query:
    query rewrite → multi-query → hybrid BM25+vector search → rerank → citations → answer.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = run_rag_query(
            body.query,
            top_k=body.top_k,
            retrieve_k=body.retrieve_k,
            use_query_rewrite=body.use_query_rewrite,
            use_multi_query=body.use_multi_query,
            use_hybrid_search=body.use_hybrid_search,
            use_reranking=body.use_reranking,
            use_graph_rag=body.use_graph_rag,
            generate_answer=body.generate_answer,
            use_llm=body.use_llm,
        )
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/rag/index")
def rag_clear_index():
    """Clear the entire RAG index."""
    get_rag_store().clear()
    return {"status": "cleared"}


@app.post("/api/rag/evaluate")
def rag_run_evaluation(body: RAGEvalRequest):
    """Run RAG performance evaluation on the sample corpus."""
    try:
        return run_evaluation(use_graph_rag=body.use_graph_rag, top_k=body.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/rag/eval/report")
def rag_evaluation_report():
    """Return the latest RAG evaluation JSON report."""
    if not os.path.exists(RAG_EVAL_RESULTS_PATH):
        raise HTTPException(
            status_code=404,
            detail="No RAG evaluation report found. POST /api/rag/evaluate first.",
        )
    import json
    with open(RAG_EVAL_RESULTS_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


# --------------------------------------------------------------------------
# Serve the frontend (single-page app)
# --------------------------------------------------------------------------

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))


@app.get("/")
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path, media_type="text/html")


@app.get("/style.css")
def serve_frontend_css():
    path = os.path.join(FRONTEND_DIR, "style.css")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="style.css not found")
    return FileResponse(path, media_type="text/css")


@app.get("/script.js")
def serve_frontend_js():
    path = os.path.join(FRONTEND_DIR, "script.js")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="script.js not found")
    return FileResponse(path, media_type="application/javascript")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
