"""RAG retrieval evaluation and performance reporting."""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmark"))
import hf_cache  # noqa: F401 — set HF_HOME before model downloads

from embedding_benchmark_runner import LABELED_QUERIES, build_corpus, relevant_indices
from chunking import chunk_recursive
from embeddings.local_models import clear_model_cache
from preprocessing import clean_text

from .indexer import index_document
from .pipeline import run_rag_query
from .store import get_rag_store, make_eval_store, set_rag_store

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "benchmark", "rag_evaluation_results.json")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "RAG_EVALUATION_REPORT.md")


def recall_at_k(retrieved_ids: List[str], relevant_slugs: set, chunk_records: list) -> float:
    if not relevant_slugs:
        return 0.0
    hits = 0
    for cid in retrieved_ids:
        rec = next((c for c in chunk_records if c.chunk_id == cid), None)
        if not rec:
            continue
        slug = rec.document_name.rsplit(".", 1)[0].lower()
        if slug in relevant_slugs or any(m in rec.text.lower() for m in relevant_slugs):
            hits += 1
    return min(1.0, hits / max(1, len(relevant_slugs)))


def mrr(retrieved_ids: List[str], relevant_markers: list, chunk_records: list) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        rec = next((c for c in chunk_records if c.chunk_id == cid), None)
        if not rec:
            continue
        hay = (rec.document_name + " " + rec.text).lower()
        if any(m.lower() in hay for m in relevant_markers):
            return 1.0 / rank
    return 0.0


def _build_eval_index() -> list:
    """Build temporary index from sample_docs corpus into the isolated eval store."""
    store = get_rag_store()
    store.clear()

    corpus = build_corpus()
    for doc_slug in {c["slug"] for c in corpus}:
        doc_chunks = [c for c in corpus if c["slug"] == doc_slug]
        if not doc_chunks:
            continue
        full_text = "\n\n".join(c["text"] for c in doc_chunks)
        filename = doc_chunks[0]["filename"]
        index_document(
            document_id=doc_slug,
            document_name=filename,
            cleaned_text=full_text,
        )

    clear_model_cache()
    return corpus


def run_evaluation(*, use_graph_rag: bool = False, top_k: int = 5) -> dict:
    """Run RAG pipeline on labeled queries without touching the live user index."""
    t_start = time.perf_counter()
    live_store = get_rag_store()
    eval_store = make_eval_store()
    set_rag_store(eval_store)

    try:
        corpus = _build_eval_index()
        store = get_rag_store()
        chunk_records = store.all_chunks()

        query_results = []
        recalls = []
        mrrs = []
        latencies = []

        configs = [
            {"name": "hybrid_only", "use_reranking": False, "use_multi_query": False, "use_graph_rag": False},
            {"name": "hybrid_multi_query", "use_reranking": False, "use_multi_query": True, "use_graph_rag": False},
            {"name": "full_rag", "use_reranking": True, "use_multi_query": True, "use_graph_rag": use_graph_rag},
        ]

        config_scores = {c["name"]: {"recall": [], "mrr": [], "latency_ms": []} for c in configs}

        for query_text, markers in LABELED_QUERIES:
            relevant = relevant_indices(corpus, markers)
            if not relevant:
                continue
            relevant_slugs = {corpus[i]["slug"] for i in relevant}

            for cfg in configs:
                t0 = time.perf_counter()
                result = run_rag_query(
                    query_text,
                    top_k=top_k,
                    use_query_rewrite=True,
                    use_multi_query=cfg["use_multi_query"],
                    use_reranking=cfg["use_reranking"],
                    use_graph_rag=cfg["use_graph_rag"],
                    generate_answer=False,
                    use_llm=False,
                )
                elapsed = (time.perf_counter() - t0) * 1000
                retrieved_ids = [c.chunk.chunk_id for c in result.contexts]

                r = recall_at_k(retrieved_ids, relevant_slugs, chunk_records)
                m = mrr(retrieved_ids, markers, chunk_records)

                config_scores[cfg["name"]]["recall"].append(r)
                config_scores[cfg["name"]]["mrr"].append(m)
                config_scores[cfg["name"]]["latency_ms"].append(elapsed)

                if cfg["name"] == "full_rag":
                    recalls.append(r)
                    mrrs.append(m)
                    latencies.append(elapsed)
                    query_results.append({
                        "query": query_text,
                        "rewritten_query": result.rewritten_query,
                        "recall_at_k": round(r, 4),
                        "mrr": round(m, 4),
                        "latency_ms": round(elapsed, 2),
                        "retrieved_count": len(result.contexts),
                    })

        def avg(vals: list) -> float:
            return statistics.mean(vals) if vals else 0.0

        report = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "corpus_documents": len({c["slug"] for c in corpus}),
            "corpus_chunks": len(corpus),
            "queries_evaluated": len(query_results),
            "top_k": top_k,
            "pipeline_stages": [
                "query_rewrite",
                "multi_query",
                "hybrid_search_bm25_vector",
                "context_reranking",
                "citation_generation",
                "graph_rag_optional",
            ],
            "full_rag_metrics": {
                "mean_recall_at_k": round(avg(recalls), 4),
                "mean_mrr": round(avg(mrrs), 4),
                "mean_latency_ms": round(avg(latencies), 2),
                "p95_latency_ms": round(
                    sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0, 2
                ),
            },
            "config_comparison": {
                name: {
                    "mean_recall_at_k": round(avg(scores["recall"]), 4),
                    "mean_mrr": round(avg(scores["mrr"]), 4),
                    "mean_latency_ms": round(avg(scores["latency_ms"]), 2),
                }
                for name, scores in config_scores.items()
            },
            "per_query": query_results,
            "total_eval_time_seconds": round(time.perf_counter() - t_start, 2),
            "isolated_eval_store": True,
        }

        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        with open(RESULTS_PATH, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2, ensure_ascii=False)

        _write_markdown_report(report)
        return report
    finally:
        set_rag_store(live_store)


def _write_markdown_report(report: dict) -> None:
    full = report["full_rag_metrics"]
    lines = [
        "# RAG Performance Evaluation Report",
        "",
        f"**Generated:** {report['generated_at']}",
        "",
        "## Overview",
        "",
        "End-to-end evaluation of the Advanced RAG pipeline on the sample document corpus.",
        "",
        "## Pipeline Stages",
        "",
    ]
    for stage in report["pipeline_stages"]:
        lines.append(f"- {stage.replace('_', ' ').title()}")
    lines.extend([
        "",
        "## Full RAG Configuration Metrics",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Mean Recall@{report['top_k']} | {full['mean_recall_at_k']} |",
        f"| Mean MRR | {full['mean_mrr']} |",
        f"| Mean Latency (ms) | {full['mean_latency_ms']} |",
        f"| P95 Latency (ms) | {full['p95_latency_ms']} |",
        "",
        "## Configuration Comparison",
        "",
        "| Configuration | Recall@k | MRR | Latency (ms) |",
        "|---------------|----------|-----|--------------|",
    ])
    for name, metrics in report["config_comparison"].items():
        lines.append(
            f"| {name} | {metrics['mean_recall_at_k']} | {metrics['mean_mrr']} | {metrics['mean_latency_ms']} |"
        )
    lines.extend([
        "",
        "## Per-Query Results (Full RAG)",
        "",
        "| Query | Recall@k | MRR | Latency (ms) |",
        "|-------|----------|-----|--------------|",
    ])
    for q in report.get("per_query", [])[:15]:
        lines.append(
            f"| {q['query'][:50]}… | {q['recall_at_k']} | {q['mrr']} | {q['latency_ms']} |"
        )
    lines.append("")
    lines.append(f"*Evaluation completed in {report['total_eval_time_seconds']}s*")

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))


if __name__ == "__main__":
    result = run_evaluation(use_graph_rag=False)
    print(json.dumps(result["full_rag_metrics"], indent=2))
    print(f"Report written to {REPORT_PATH}")
