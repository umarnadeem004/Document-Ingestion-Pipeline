"""Index documents into the hybrid RAG store."""
from __future__ import annotations

import json
import os
from typing import List, Optional

from chunking import chunk_recursive
from embeddings.local_models import BGEEmbedder

from .models import ChunkRecord
from .store import get_rag_store

REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "..", "storage", "db", "document_registry.json")


def _load_registry_text(document_id: str) -> Optional[dict]:
    if not os.path.exists(REGISTRY_PATH):
        return None
    with open(REGISTRY_PATH, "r", encoding="utf-8") as fp:
        registry = json.load(fp)
    for entry in registry:
        if entry.get("document_id") == document_id:
            return entry
    return None


def index_document(
    document_id: str,
    document_name: str,
    cleaned_text: str,
    *,
    chunking_strategy: str = "recursive",
    embedder_name: str = "bge",
) -> dict:
    """Chunk, embed, and add a document to the RAG index."""
    if not cleaned_text.strip():
        raise ValueError("Cannot index empty document text")

    if chunking_strategy != "recursive":
        raise ValueError("RAG indexing currently supports recursive chunking only")

    chunks = chunk_recursive(cleaned_text, target_chunk_size_words=200, max_chunk_size_words=300)
    if not chunks:
        raise ValueError("No chunks produced from document text")

    embedder = BGEEmbedder()
    texts = [c.text for c in chunks]
    vectors = embedder.embed(texts)

    records: List[ChunkRecord] = []
    for i, chunk in enumerate(chunks):
        records.append(
            ChunkRecord(
                chunk_id=f"{document_id}::{chunk.chunk_id}",
                document_id=document_id,
                document_name=document_name,
                text=chunk.text,
                chunk_index=i,
                metadata={"method": chunk.method, "word_count": chunk.word_count},
            )
        )

    store = get_rag_store()
    added = store.add_chunks(records, vectors, embedding_model=embedder.name)
    return {
        "document_id": document_id,
        "document_name": document_name,
        "chunks_indexed": added,
        "total_chunks": len(records),
        "embedding_model": embedder.name,
    }


def index_from_registry(document_id: str) -> dict:
    """Index a document already in the dedup registry (re-reads stored upload file)."""
    entry = _load_registry_text(document_id)
    if not entry:
        raise ValueError(f"Document {document_id} not found in registry")

    stored_path = entry.get("stored_path")
    if stored_path and os.path.isfile(stored_path):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from app import process_document

        filename = entry.get("document_name") or os.path.basename(stored_path)
        with open(stored_path, "rb") as fp:
            file_bytes = fp.read()
        result = process_document(
            filename,
            file_bytes,
            chunking_strategies=["recursive"],
            document_id=document_id,
            save_file=False,
        )
        return index_document(
            document_id=document_id,
            document_name=result["filename"],
            cleaned_text=result["extracted_text"],
        )

    text = entry.get("text_sample", "")
    if not text:
        raise ValueError(f"No stored file or text for document {document_id}")

    return index_document(
        document_id=document_id,
        document_name=entry.get("document_name", document_id),
        cleaned_text=text,
    )


def index_upload_result(result: dict) -> dict:
    """Index a document from a /api/upload result payload."""
    return index_document(
        document_id=result["document_id"],
        document_name=result["filename"],
        cleaned_text=result["extracted_text"],
    )
