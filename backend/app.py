"""
Document Ingestion Pipeline - FastAPI application.

Exposes a Document Upload API that accepts one or more documents
(PDF, DOCX, HTML, or scanned/image-based PDFs requiring OCR), runs them
through the full pipeline (extraction -> cleaning -> language detection ->
metadata extraction -> duplicate detection -> chunking with 3 strategies)
and returns extracted text, metadata, and generated chunks as JSON.
"""
from __future__ import annotations

import json
import os
import sys
import time
import threading
from typing import List, Optional

# Use local Hugging Face cache before any model libraries are imported.
sys.path.insert(0, os.path.dirname(__file__))
import hf_cache  # noqa: F401


def _load_dotenv() -> None:
    """Load key=value pairs from repo-root or backend .env without overriding existing env."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", ".env"),
        os.path.join(os.path.dirname(__file__), ".env"),
    ]
    for path in candidates:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("'").strip('"')
                    if key and key not in os.environ:
                        os.environ[key] = value
        except OSError:
            pass
        break


_load_dotenv()

from fastapi import BackgroundTasks, FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dedup import delete_document, list_registered_documents, clear_registry
from pipeline_service import (
    UPLOADS_DIR,
    PROCESSED_DIR,
    process_document,
    validate_chunk_strategies,
)
from rag import (
    get_rag_store,
    index_upload_result,
    index_from_registry,
    run_rag_query,
    run_evaluation,
    RESULTS_PATH as RAG_EVAL_RESULTS_PATH,
)
from rag.llm_client import llm_configured as _llm_configured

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


def _warm_rag_models() -> None:
    """Load embedder + reranker once in the background so the first chat is faster."""
    try:
        from embeddings.local_models import BGEEmbedder
        from rag.reranker import _get_cross_encoder

        print("[rag] warming embedding model…", flush=True)
        BGEEmbedder().embed(["warmup"], is_query=True)
        print("[rag] warming reranker…", flush=True)
        _get_cross_encoder()
        print("[rag] model warmup complete", flush=True)
    except Exception as exc:
        print(f"[rag] model warmup skipped: {exc}", flush=True)


@app.on_event("startup")
def _on_startup() -> None:
    threading.Thread(target=_warm_rag_models, daemon=True).start()


# --------------------------------------------------------------------------
# API Schemas
# --------------------------------------------------------------------------

class DocumentListItem(BaseModel):
    document_id: str
    document_name: str


class RAGIndexRequest(BaseModel):
    document_id: str


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = 4
    retrieve_k: int = 8
    use_query_rewrite: bool = True
    use_multi_query: bool = False
    use_hybrid_search: bool = True
    use_reranking: bool = True
    use_graph_rag: bool = False
    generate_answer: bool = True
    use_llm: bool = True
    chat_history: List[ChatMessage] = []


class RAGEvalRequest(BaseModel):
    use_graph_rag: bool = False
    top_k: int = 5


class GuardrailConfigUpdate(BaseModel):
    prompt_injection: bool
    jailbreak: bool
    pii_leakage: bool
    toxic_content: bool
    data_exfiltration: bool


class AgentQueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = True
    chat_history: List[ChatMessage] = []


class AgentDemoRequest(BaseModel):
    query: str = "Summarize the key findings from the indexed documents."


# --------------------------------------------------------------------------
# API Endpoints
# --------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "Document Ingestion Pipeline",
        "openai_configured": _llm_configured(),
    }


def _index_upload_results_background(payloads: List[dict]) -> None:
    """Embed/index uploaded docs without blocking the upload HTTP response."""
    for result in payloads:
        try:
            index_upload_result(result)
        except Exception as rag_err:
            print(f"[rag] background index failed for {result.get('filename')}: {rag_err}")


@app.post("/api/upload")
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    strategies: Optional[str] = Query(
        default=None,
        description="Comma-separated list of chunking strategies to run: fixed_size,recursive,semantic. Defaults to all three.",
    ),
    index_rag: bool = Query(
        default=True,
        description="Automatically index non-duplicate documents into the RAG store (runs in background).",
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
        try:
            validate_chunk_strategies(strategy_list)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    results = []
    errors = []
    pending_rag: List[dict] = []

    for f in files:
        filename = f.filename or "unnamed"
        try:
            if not f.filename:
                errors.append({"filename": filename, "error": "Missing filename"})
                continue
            file_bytes = await f.read()
            if len(file_bytes) == 0:
                errors.append({"filename": filename, "error": "Empty file"})
                continue
            result = process_document(filename, file_bytes, chunking_strategies=strategy_list)
            if index_rag and not result.get("duplicate_check", {}).get("is_duplicate"):
                result["rag_index"] = {"status": "queued"}
                pending_rag.append(result)
            results.append(result)
        except Exception as e:
            errors.append({"filename": filename, "error": str(e)})

    if pending_rag:
        background_tasks.add_task(_index_upload_results_background, pending_rag)

    return {
        "processed_count": len(results),
        "error_count": len(errors),
        "results": results,
        "errors": errors,
    }


@app.get("/api/documents")
def get_registered_documents(full: bool = Query(default=False, description="Whether to return full processed document details")):
    """Returns all documents currently registered in the deduplication store."""
    if full:
        results = []
        if os.path.isdir(PROCESSED_DIR):
            for name in os.listdir(PROCESSED_DIR):
                if name.endswith(".json"):
                    path = os.path.join(PROCESSED_DIR, name)
                    try:
                        with open(path, "r", encoding="utf-8") as fp:
                            results.append(json.load(fp))
                    except Exception:
                        pass
        return {"documents": results}
    return {"documents": list_registered_documents()}


@app.delete("/api/documents")
def clear_documents():
    """Clears the deduplication registry, uploaded files, and the live RAG index."""
    docs = list_registered_documents()
    clear_registry()
    removed_files = 0
    if os.path.isdir(UPLOADS_DIR):
        for name in os.listdir(UPLOADS_DIR):
            path = os.path.join(UPLOADS_DIR, name)
            if os.path.isfile(path) and name != ".gitkeep":
                try:
                    os.remove(path)
                    removed_files += 1
                except OSError:
                    pass
    if os.path.isdir(PROCESSED_DIR):
        for name in os.listdir(PROCESSED_DIR):
            path = os.path.join(PROCESSED_DIR, name)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
    get_rag_store().clear()
    return {
        "status": "cleared",
        "documents_cleared": len(docs),
        "files_removed": removed_files,
        "rag_index_cleared": True,
    }


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: str):
    """Remove a single document from the registry, disk, and RAG index."""
    found, stored_path = delete_document(document_id)
    if not found:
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

    processed_path = os.path.join(PROCESSED_DIR, f"{document_id}.json")
    if os.path.isfile(processed_path):
        try:
            os.remove(processed_path)
        except OSError:
            pass

    rag_removed = get_rag_store().remove_document(document_id)

    return {
        "status": "deleted",
        "document_id": document_id,
        "file_removed": file_removed,
        "rag_chunks_removed": rag_removed,
    }


@app.get("/api/documents/{document_id}/file")
def get_document_file(document_id: str):
    """Retrieve the original uploaded file bytes for preview."""
    if not os.path.isdir(UPLOADS_DIR):
        raise HTTPException(status_code=404, detail="Uploads directory not found")
    for name in os.listdir(UPLOADS_DIR):
        if name.startswith(f"{document_id}_"):
            path = os.path.join(UPLOADS_DIR, name)
            return FileResponse(path)
    raise HTTPException(status_code=404, detail=f"File for document {document_id} not found")


@app.get("/api/benchmark/report")
def get_benchmark_report():
    """Returns the latest chunking-strategy benchmark report JSON."""
    report_path = os.path.join(os.path.dirname(__file__), "benchmark", "benchmark_results.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="No benchmark report found. Run benchmark_runner.py first.")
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
    stats = get_rag_store().stats()
    stats["openai_configured"] = _llm_configured()
    return stats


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
    
    # 1. Run Input Guardrail Check
    from guardrails.detector import check_input_safety, check_output_safety
    is_safe, blocked_reason, sanitized_query = check_input_safety(body.query)
    if not is_safe:
        return {
            "query": body.query,
            "rewritten_query": body.query,
            "multi_queries": [body.query],
            "contexts": [],
            "citations": [],
            "answer": f"Blocked by safety policy: {blocked_reason}",
            "graph_expanded_chunks": [],
            "timings_ms": {},
            "config": {},
            "answer_error": f"Security Block: {blocked_reason}"
        }

    try:
        result = run_rag_query(
            sanitized_query,
            top_k=body.top_k,
            retrieve_k=body.retrieve_k,
            use_query_rewrite=body.use_query_rewrite,
            use_multi_query=body.use_multi_query,
            use_hybrid_search=body.use_hybrid_search,
            use_reranking=body.use_reranking,
            use_graph_rag=body.use_graph_rag,
            generate_answer=body.generate_answer,
            use_llm=body.use_llm,
            chat_history=[m.model_dump() for m in body.chat_history],
        )
        res_dict = result.to_dict()

        # 1b. Note if the input query itself was sanitized (PII redacted, not blocked)
        if blocked_reason:
            res_dict["input_guardrail_notice"] = blocked_reason

        # 2. Run Output Guardrail Check on synthesized answer
        if res_dict.get("answer"):
            out_safe, out_reason, sanitized_answer = check_output_safety(res_dict["answer"])
            if not out_safe:
                res_dict["answer"] = sanitized_answer
                res_dict["answer_error"] = f"Security Sanitization: {out_reason}"

        return res_dict
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/rag/index")
def rag_clear_index():
    """Clear the entire RAG index."""
    get_rag_store().clear()
    return {"status": "cleared"}


@app.post("/api/rag/evaluate")
def rag_run_evaluation(body: RAGEvalRequest):
    """Run RAG performance evaluation on the sample corpus (isolated from live index)."""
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
    with open(RAG_EVAL_RESULTS_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


# --------------------------------------------------------------------------
# AI Prompt Security & Guardrails API
# --------------------------------------------------------------------------

@app.get("/api/guardrails/config")
def get_guardrail_config():
    from guardrails.detector import load_config
    return load_config()

@app.post("/api/guardrails/config")
def update_guardrail_config(body: GuardrailConfigUpdate):
    from guardrails.detector import save_config
    save_config(body.model_dump())
    return {"status": "updated"}

@app.post("/api/guardrails/evaluate")
def run_guardrails_evaluation():
    from guardrails.test_suite import run_evaluation
    try:
        return run_evaluation()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/guardrails/report")
def get_guardrails_report():
    report_path = os.path.join(os.path.dirname(__file__), "benchmark", "guardrail_results.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="No guardrails report found. POST /api/guardrails/evaluate first.")
    with open(report_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


# --------------------------------------------------------------------------
# Multi-Agent System API
# --------------------------------------------------------------------------
# All `agents.*` imports below are lazy (inside each handler), matching the
# guardrails endpoints above — a missing/broken optional dependency
# (langgraph/crewai/ag2) only fails that one call, never app startup.

@app.post("/api/agents/query")
def agents_query(body: AgentQueryRequest):
    """Run the 5-agent LangGraph workflow: Research -> Retrieval -> Summarization -> Validation -> Security."""
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        from agents import run_agent_workflow
        result = run_agent_workflow(
            body.query,
            top_k=body.top_k,
            use_llm=body.use_llm,
            chat_history=[m.model_dump() for m in body.chat_history],
        )
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/agents/evaluate")
def agents_run_evaluation():
    """Run the agent performance benchmark suite; writes and returns the JSON report."""
    try:
        from agents.evaluation import run_evaluation as run_agent_evaluation
        return run_agent_evaluation()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/agents/report")
def agents_get_report():
    report_path = os.path.join(os.path.dirname(__file__), "benchmark", "agent_performance_results.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="No agent performance report found. POST /api/agents/evaluate first.")
    with open(report_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


@app.get("/api/agents/workflow-diagram")
def agents_workflow_diagram(regenerate: bool = Query(default=False)):
    """Return the LangGraph workflow as Mermaid source; cached to disk, regenerable on demand."""
    diagram_path = os.path.join(os.path.dirname(__file__), "benchmark", "agent_workflow.mmd")
    try:
        if regenerate or not os.path.exists(diagram_path):
            from agents import export_workflow_diagram
            mermaid_src = export_workflow_diagram()
            os.makedirs(os.path.dirname(diagram_path), exist_ok=True)
            with open(diagram_path, "w", encoding="utf-8") as fp:
                fp.write(mermaid_src)
        else:
            with open(diagram_path, "r", encoding="utf-8") as fp:
                mermaid_src = fp.read()
        return {"format": "mermaid", "diagram": mermaid_src}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/agents/demo/crewai")
def agents_demo_crewai(body: AgentDemoRequest):
    """Standalone CrewAI demo: the same 5 roles collaborating as a Crew."""
    try:
        from agents.crewai_demo import run_crewai_demo
        return run_crewai_demo(body.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/agents/demo/autogen")
def agents_demo_autogen(body: AgentDemoRequest):
    """Standalone AutoGen (AG2) demo: two agents conversing to double-check a borderline answer."""
    try:
        from agents.autogen_demo import run_autogen_demo
        return run_autogen_demo(body.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------------------------------
# Serve the frontend (single-page app)
# --------------------------------------------------------------------------

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))


@app.get("/")
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path, media_type="text/html", headers={
        "Cache-Control": "no-cache, must-revalidate",
        "Pragma": "no-cache",
    })


@app.get("/style.css")
def serve_frontend_css():
    path = os.path.join(FRONTEND_DIR, "style.css")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="style.css not found")
    return FileResponse(path, media_type="text/css", headers={
        "Cache-Control": "no-cache, must-revalidate",
        "Pragma": "no-cache",
    })


@app.get("/script.js")
def serve_frontend_js():
    path = os.path.join(FRONTEND_DIR, "script.js")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="script.js not found")
    return FileResponse(path, media_type="application/javascript", headers={
        "Cache-Control": "no-cache, must-revalidate",
        "Pragma": "no-cache",
    })


# Re-export for any old imports that expected process_document on app.
__all__ = ["app", "process_document"]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
