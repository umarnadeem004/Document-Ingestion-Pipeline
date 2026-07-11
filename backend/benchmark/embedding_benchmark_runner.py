"""
Embedding × Vector-DB Benchmark Runner.

Builds a retrieval corpus from recursive chunks of sample_docs, embeds with
each configured model, indexes in each vector DB, and measures latency,
Recall@k, Precision@k, and memory for a labeled query set.

Run: python3 embedding_benchmark_runner.py
Writes: embedding_benchmark_results.json
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import hf_cache  # noqa: F401 — use E: HF cache before loading models

from benchmark_runner import extract_text_for_file
from chunking import chunk_recursive
from embeddings import get_all_embedders
from embeddings.openai_embedder import OpenAIEmbedder
from embeddings.local_models import clear_model_cache
from embeddings.base import BaseEmbedder
from preprocessing import clean_text
from vectordb import create_vector_db
from vectordb.base import BaseVectorDB

SAMPLE_DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "embedding_benchmark_results.json")
CHUNK_STRATEGY = "recursive"
TOP_K = 5

# Labeled queries: (query_text, list of substring markers that identify relevant chunks)
LABELED_QUERIES = [
    ("machine learning supervised unsupervised reinforcement", ["machine learning", "machine_learning"]),
    ("how does the water cycle evaporation precipitation work", ["water cycle", "water_cycle"]),
    ("renewable energy storage batteries grid", ["renewable energy", "renewable_energy"]),
    ("cybersecurity encryption authentication threats", ["cybersecurity", "cyber"]),
    ("climate change greenhouse gas emissions warming", ["climate change", "climate_change", "تغير المناخ", "موسمیاتی"]),
    ("neural networks deep learning backpropagation", ["neural network", "neural_network"]),
    ("blockchain decentralized ledger cryptocurrency", ["blockchain"]),
    ("nutrition macronutrients vitamins minerals diet", ["nutrition"]),
    ("astrophysics stars galaxies universe cosmology", ["astrophysics", "astro"]),
    ("financial markets stocks bonds diversification", ["financial market", "financial_market"]),
]


def build_corpus():
    """Extract, clean, and chunk all sample docs; return chunk records."""
    files = sorted(glob.glob(os.path.join(SAMPLE_DOCS_DIR, "*")))
    files = [f for f in files if os.path.splitext(f)[1].lower() in (".pdf", ".docx", ".html", ".htm")]

    chunks = []
    for path in files:
        filename = os.path.basename(path)
        slug = filename.rsplit(".", 1)[0].lower()
        try:
            raw = extract_text_for_file(path)
        except Exception as e:
            print(f"  skip {filename}: {e}")
            continue
        cleaned = clean_text(raw)
        if not cleaned.strip():
            continue
        for c in chunk_recursive(cleaned, target_chunk_size_words=200, max_chunk_size_words=300):
            chunks.append({
                "chunk_id": f"{slug}::{c.chunk_id}",
                "filename": filename,
                "slug": slug,
                "text": c.text,
            })
    return chunks


def relevant_indices(chunks: list, markers: list[str]) -> set[int]:
    found = set()
    for i, ch in enumerate(chunks):
        hay = (ch["slug"] + " " + ch["text"]).lower()
        for m in markers:
            if m.lower() in hay:
                found.add(i)
                break
    return found


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len(top & relevant) / len(relevant)


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for i in top if i in relevant) / k


def embed_corpus_and_queries(embedder: BaseEmbedder, chunks: list, queries: list):
    """
    Embed the corpus once and all query vectors once for a given model.
    Reused across every vector DB so we isolate DB latency from embedding cost
    (embedding is identical for a model regardless of which DB indexes it).
    """
    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    corpus_vectors = embedder.embed(texts)
    embed_ms = (time.perf_counter() - t0) * 1000

    query_data = []
    for query_text, markers in queries:
        rel = relevant_indices(chunks, markers)
        if not rel:
            continue
        q_vec = embedder.embed([query_text], is_query=True)[0]
        query_data.append((q_vec, rel))

    return corpus_vectors, query_data, embed_ms


def run_combo(
    embedder: BaseEmbedder,
    vdb_name: str,
    chunks: list,
    corpus_vectors: list,
    query_data: list,
    embed_ms: float,
) -> dict | None:
    print(f"  {embedder.name} × {vdb_name} ...", flush=True)
    try:
        tracemalloc.start()

        vdb: BaseVectorDB = create_vector_db(vdb_name, embedder.dimension)
        info = vdb.info() if hasattr(vdb, "info") else None
        if info and not info.available:
            tracemalloc.stop()
            return {
                "embedding_model": embedder.name,
                "vector_db": vdb_name,
                "skipped": True,
                "skip_reason": info.skip_reason,
            }

        t0 = time.perf_counter()
        vdb.index(corpus_vectors, ids=[str(i) for i in range(len(corpus_vectors))])
        index_ms = (time.perf_counter() - t0) * 1000

        latencies = []
        recalls = []
        precisions = []

        for q_vec, rel in query_data:
            t0 = time.perf_counter()
            hits = vdb.query(q_vec, k=TOP_K)
            latencies.append((time.perf_counter() - t0) * 1000)
            retrieved = [h.index for h in hits]
            recalls.append(recall_at_k(retrieved, rel, TOP_K))
            precisions.append(precision_at_k(retrieved, rel, TOP_K))

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        vdb.close()

        return {
            "embedding_model": embedder.name,
            "vector_db": vdb_name,
            "embedding_dimension": embedder.dimension,
            "skipped": False,
            "corpus_chunks": len(corpus_vectors),
            "num_queries": len(recalls),
            "embed_time_ms": round(embed_ms, 2),
            "index_time_ms": round(index_ms, 2),
            "avg_query_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0,
            "recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0,
            "precision_at_k": round(statistics.mean(precisions), 4) if precisions else 0,
            "memory_kb": round(peak / 1024, 2),
            "index_size_bytes": vdb.memory_bytes() if hasattr(vdb, "memory_bytes") else 0,
        }
    except Exception as e:
        try:
            tracemalloc.stop()
        except Exception:
            pass
        print(f"    FAILED: {e}")
        return {
            "embedding_model": embedder.name,
            "vector_db": vdb_name,
            "skipped": True,
            "skip_reason": str(e),
        }


def build_recommendation(results: list[dict]) -> str:
    active = [r for r in results if not r.get("skipped")]
    if not active:
        return "No embedding × vector-DB combinations completed successfully."

    max_recall = max(r["recall_at_k"] for r in active) or 1
    max_lat = max(r["avg_query_latency_ms"] for r in active) or 1
    max_mem = max(r["memory_kb"] for r in active) or 1

    scored = []
    for r in active:
        recall_s = r["recall_at_k"] / max_recall if max_recall else 0
        lat_s = 1 - (r["avg_query_latency_ms"] / max_lat) if max_lat else 0
        mem_s = 1 - (r["memory_kb"] / max_mem) if max_mem else 0
        composite = 0.5 * recall_s + 0.25 * lat_s + 0.25 * mem_s
        scored.append((composite, r))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scored[0]
    return (
        f"Based on this benchmark, **{best['embedding_model']} + {best['vector_db']}** "
        f"scored highest overall (composite {best_score:.3f}), with Recall@{TOP_K}="
        f"{best['recall_at_k']:.3f}, Precision@{TOP_K}={best['precision_at_k']:.3f}, "
        f"avg query latency {best['avg_query_latency_ms']:.2f}ms, and peak memory "
        f"{best['memory_kb']:.1f}KB. "
        f"FAISS is recommended when raw query speed matters most; Chroma offers a "
        f"convenient embedded store for prototyping; Milvus Lite suits larger corpora "
        f"that may later migrate to a standalone Milvus cluster."
    )


def run_benchmark():
    print("Building chunk corpus from sample_docs …", flush=True)
    chunks = build_corpus()
    print(f"  {len(chunks)} chunks from sample_docs (strategy: {CHUNK_STRATEGY})", flush=True)

    embedders = get_all_embedders()
    vdb_names = ["faiss", "chroma", "milvus"]
    results = []

    for embedder in embedders:
        if isinstance(embedder, OpenAIEmbedder) and not embedder.available:
            info = embedder.info()
            for vdb_name in vdb_names:
                results.append({
                    "embedding_model": embedder.name,
                    "vector_db": vdb_name,
                    "skipped": True,
                    "skip_reason": info.skip_reason,
                })
            continue

        # Embed corpus + queries once per model, then reuse across all vector DBs.
        try:
            print(f"  Embedding corpus with {embedder.name} …", flush=True)
            corpus_vectors, query_data, embed_ms = embed_corpus_and_queries(
                embedder, chunks, LABELED_QUERIES
            )
        except Exception as e:
            print(f"    FAILED to load/embed with {embedder.name}: {e}", flush=True)
            for vdb_name in vdb_names:
                results.append({
                    "embedding_model": embedder.name,
                    "vector_db": vdb_name,
                    "skipped": True,
                    "skip_reason": f"embedding failed: {e}",
                })
            clear_model_cache()
            continue

        for vdb_name in vdb_names:
            row = run_combo(embedder, vdb_name, chunks, corpus_vectors, query_data, embed_ms)
            if row:
                results.append(row)
        clear_model_cache()

    report = {
        "chunk_strategy": CHUNK_STRATEGY,
        "top_k": TOP_K,
        "corpus_chunks": len(chunks),
        "num_queries": len(LABELED_QUERIES),
        "combinations": results,
        "recommendation": build_recommendation(results),
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nEmbedding benchmark complete. Report: {RESULTS_PATH}")
    for r in results:
        if r.get("skipped"):
            print(f"  SKIP {r['embedding_model']} × {r['vector_db']}: {r.get('skip_reason')}")
        else:
            print(
                f"  {r['embedding_model']:18s} × {r['vector_db']:6s}  "
                f"recall={r['recall_at_k']:.3f}  prec={r['precision_at_k']:.3f}  "
                f"lat={r['avg_query_latency_ms']:.2f}ms  mem={r['memory_kb']:.1f}KB"
            )
    return report


if __name__ == "__main__":
    run_benchmark()
