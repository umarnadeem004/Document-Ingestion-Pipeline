"""Partial embedding benchmark: BGE-Large only (fits in available RAM)."""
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
from embeddings.local_models import BGEEmbedder, clear_model_cache

if __name__ == "__main__":
    print("Building corpus...")
    chunks = build_corpus()
    print(f"  {len(chunks)} chunks")

    embedder = BGEEmbedder()
    results = []
    print("Embedding with BGE-Large...")
    corpus_vectors, query_data, embed_ms = embed_corpus_and_queries(
        embedder, chunks, LABELED_QUERIES
    )
    for vdb in ["faiss", "chroma", "milvus"]:
        row = run_combo(embedder, vdb, chunks, corpus_vectors, query_data, embed_ms)
        if row:
            results.append(row)
    clear_model_cache()

    report = {
        "chunk_strategy": "recursive",
        "top_k": 5,
        "corpus_chunks": len(chunks),
        "num_queries": len(LABELED_QUERIES),
        "combinations": results,
        "recommendation": build_recommendation(results),
        "note": "Partial run: BGE-Large only. E5/Instructor-XL require more free RAM to download.",
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Done: {RESULTS_PATH}")
    for r in results:
        if r.get("skipped"):
            print(f"  SKIP {r['embedding_model']} x {r['vector_db']}")
        else:
            print(
                f"  {r['embedding_model']} x {r['vector_db']}: "
                f"recall={r['recall_at_k']:.3f} lat={r['avg_query_latency_ms']:.2f}ms"
            )
