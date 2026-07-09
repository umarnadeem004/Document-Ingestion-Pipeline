"""
Run embedding benchmark for ONE model at a time and merge into results JSON.

Usage (run each in a fresh terminal, one after another):
  py -3.13 run_single_model.py e5
  py -3.13 run_single_model.py instructor

Models: bge | e5 | instructor
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.embedding_benchmark_runner import (
    RESULTS_PATH,
    LABELED_QUERIES,
    build_corpus,
    build_recommendation,
    embed_corpus_and_queries,
    run_combo,
)
from embeddings.local_models import BGEEmbedder, E5Embedder, InstructorEmbedder, clear_model_cache

MODELS = {
    "bge": BGEEmbedder,
    "e5": E5Embedder,
    "instructor": InstructorEmbedder,
}


def _load_existing() -> list[dict]:
    if not os.path.exists(RESULTS_PATH):
        return []
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("combinations", [])


def _merge_results(existing: list[dict], new_rows: list[dict], model_name: str) -> list[dict]:
    """Replace prior rows for this model; keep other models."""
    kept = [r for r in existing if r.get("embedding_model") != model_name]
    return kept + new_rows


def main(model_key: str) -> None:
    if model_key not in MODELS:
        print(f"Unknown model '{model_key}'. Choose: {', '.join(MODELS)}")
        sys.exit(1)

    embedder = MODELS[model_key]()
    model_name = embedder.name

    print("Building corpus...")
    chunks = build_corpus()
    print(f"  {len(chunks)} chunks")
    print(f"Embedding with {model_name}...")

    corpus_vectors, query_data, embed_ms = embed_corpus_and_queries(
        embedder, chunks, LABELED_QUERIES
    )
    new_rows = []
    for vdb in ["faiss", "chroma", "milvus"]:
        row = run_combo(embedder, vdb, chunks, corpus_vectors, query_data, embed_ms)
        if row:
            new_rows.append(row)
    clear_model_cache()

    existing = _load_existing()
    merged = _merge_results(existing, new_rows, model_name)

    report = {
        "chunk_strategy": "recursive",
        "top_k": 5,
        "corpus_chunks": len(chunks),
        "num_queries": len(LABELED_QUERIES),
        "combinations": merged,
        "recommendation": build_recommendation([r for r in merged if not r.get("skipped")]),
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone: {RESULTS_PATH}")
    for r in new_rows:
        if r.get("skipped"):
            print(f"  SKIP {r['embedding_model']} x {r['vector_db']}: {r.get('skip_reason', '')[:80]}")
        else:
            print(
                f"  {r['embedding_model']} x {r['vector_db']}: "
                f"recall={r['recall_at_k']:.3f} lat={r['avg_query_latency_ms']:.2f}ms"
            )
    print(f"Total combinations in report: {len(merged)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1].lower())
