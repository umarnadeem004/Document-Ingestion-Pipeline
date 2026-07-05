"""
Benchmark Runner.

Processes every document in /sample_docs through the full ingestion
pipeline and evaluates the three chunking strategies (fixed_size,
recursive, semantic) against each other using:

  - processing_time_ms   : wall-clock time to produce chunks
  - chunk_count           : number of chunks generated
  - avg_chunk_size_words  : average chunk size in words
  - std_chunk_size_words  : standard deviation of chunk size (consistency)
  - context_preservation  : fraction of chunks that end on a sentence
                             boundary (proxy for not cutting context off
                             mid-thought)
  - retrieval_quality     : average intra-chunk semantic coherence via
                             TF-IDF cosine similarity between sentences
                             within a chunk (proxy for how topically
                             focused, and therefore how retrievable, each
                             chunk is for a semantic search query)
  - memory_kb             : peak memory allocated while generating chunks
                             for the document (tracemalloc), reported in KB

Run: python3 benchmark_runner.py
Writes: benchmark_results.json (raw + summary) used by the /api/benchmark/report
endpoint and the frontend Benchmark view.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from extractors import extract_pdf_text, extract_scanned_pdf_text, extract_docx_text, extract_html_text
from preprocessing import clean_text
from preprocessing.stopwords import detect_script_stopwords
from chunking import chunk_fixed_size, chunk_recursive, chunk_semantic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SAMPLE_DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "benchmark_results.json")

STRATEGIES = {
    "fixed_size": lambda t: chunk_fixed_size(t, chunk_size_words=200, overlap_words=30),
    "recursive": lambda t: chunk_recursive(t, target_chunk_size_words=200, max_chunk_size_words=300),
    "semantic": lambda t: chunk_semantic(t, min_chunk_size_words=60, max_chunk_size_words=300),
}

SENTENCE_END_RE = re.compile(r"[.!?۔؟][\"')\]]?$")


def extract_text_for_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        file_bytes = f.read()

    if ext == ".pdf":
        pdf_result = extract_pdf_text(file_bytes)
        if pdf_result.needs_ocr:
            ocr_result = extract_scanned_pdf_text(file_bytes)
            return ocr_result.text
        return pdf_result.text
    elif ext == ".docx":
        return extract_docx_text(file_bytes).text
    elif ext in (".html", ".htm"):
        return extract_html_text(file_bytes).text
    else:
        raise ValueError(f"Unsupported benchmark file type: {ext}")


def context_preservation_score(chunks) -> float:
    """Fraction of chunks that end on a clean sentence boundary."""
    if not chunks:
        return 0.0
    ends_clean = sum(1 for c in chunks if SENTENCE_END_RE.search(c.text.strip()))
    return round(ends_clean / len(chunks), 4)


def retrieval_quality_score(chunks) -> float:
    """
    Average intra-chunk semantic coherence: for each chunk with 2+ sentences,
    compute the mean pairwise TF-IDF cosine similarity between its sentences.
    Higher coherence means the chunk stays "on topic", which tends to produce
    more precise embeddings and better retrieval matches in a RAG system.
    """
    from chunking.recursive import _split_into_sentences

    chunk_scores = []
    for c in chunks:
        sentences = _split_into_sentences(c.text)
        sentences = [s for s in sentences if s.strip()]

        if len(sentences) < 2:
            chunk_scores.append(1.0)  # single-sentence chunk is maximally coherent
            continue

        try:
            stop_words = detect_script_stopwords(c.text)
            vectorizer = TfidfVectorizer(stop_words=stop_words).fit(sentences)
            vectors = vectorizer.transform(sentences)
            sims = cosine_similarity(vectors)
            n = len(sentences)
            upper_tri_sum = sims.sum() - n  # subtract diagonal (self-similarity = 1)
            pair_count = n * (n - 1)
            avg_sim = upper_tri_sum / pair_count if pair_count > 0 else 0.0
            chunk_scores.append(max(0.0, avg_sim))
        except ValueError:
            chunk_scores.append(0.0)

    return round(sum(chunk_scores) / len(chunk_scores), 4) if chunk_scores else 0.0


def run_benchmark():
    files = sorted(glob.glob(os.path.join(SAMPLE_DOCS_DIR, "*")))
    files = [f for f in files if os.path.splitext(f)[1].lower() in (".pdf", ".docx", ".html", ".htm")]

    if len(files) < 20:
        print(f"WARNING: only {len(files)} documents found in {SAMPLE_DOCS_DIR}. "
              f"Run generate_sample_docs.py first for a full 20+ document benchmark.")

    per_document_results = []

    for path in files:
        filename = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        is_scanned_name = "_scanned" in filename

        print(f"Processing: {filename}")
        try:
            raw_text = extract_text_for_file(path)
        except Exception as e:
            print(f"  ! extraction failed: {e}")
            continue

        cleaned = clean_text(raw_text)
        if not cleaned.strip():
            print(f"  ! no text extracted, skipping")
            continue

        doc_result = {
            "filename": filename,
            "file_type": ext,
            "is_scanned": is_scanned_name,
            "source_word_count": len(cleaned.split()),
            "strategies": {},
        }

        for strategy_name, strategy_fn in STRATEGIES.items():
            tracemalloc.start()
            t0 = time.perf_counter()
            chunks = strategy_fn(cleaned)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            word_counts = [c.word_count for c in chunks]
            avg_words = statistics.mean(word_counts) if word_counts else 0
            std_words = statistics.pstdev(word_counts) if len(word_counts) > 1 else 0.0

            doc_result["strategies"][strategy_name] = {
                "processing_time_ms": round(elapsed_ms, 3),
                "chunk_count": len(chunks),
                "avg_chunk_size_words": round(avg_words, 2),
                "std_chunk_size_words": round(std_words, 2),
                "context_preservation": context_preservation_score(chunks),
                "retrieval_quality": retrieval_quality_score(chunks),
                "memory_kb": round(peak / 1024, 2),
            }

        per_document_results.append(doc_result)

    # ---- Aggregate summary per strategy across all documents ----
    summary_by_strategy = {}
    for strategy_name in STRATEGIES:
        metrics = {
            "processing_time_ms": [],
            "chunk_count": [],
            "avg_chunk_size_words": [],
            "std_chunk_size_words": [],
            "context_preservation": [],
            "retrieval_quality": [],
            "memory_kb": [],
        }
        for doc in per_document_results:
            s = doc["strategies"].get(strategy_name)
            if not s:
                continue
            for k in metrics:
                metrics[k].append(s[k])

        def avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        summary_by_strategy[strategy_name] = {
            "avg_processing_time_ms": avg(metrics["processing_time_ms"]),
            "avg_chunk_count": avg(metrics["chunk_count"]),
            "avg_chunk_size_words": avg(metrics["avg_chunk_size_words"]),
            "std_chunk_size_words": avg(metrics["std_chunk_size_words"]),
            "avg_context_preservation": avg(metrics["context_preservation"]),
            "avg_retrieval_quality": avg(metrics["retrieval_quality"]),
            "avg_memory_kb": avg(metrics["memory_kb"]),
        }

    recommendation = build_recommendation(summary_by_strategy)

    report = {
        "num_documents": len(per_document_results),
        "documents": per_document_results,
        "summary_by_strategy": summary_by_strategy,
        "recommendation": recommendation,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nBenchmark complete. {len(per_document_results)} documents processed.")
    print(f"Report written to: {RESULTS_PATH}")
    print("\nSummary by strategy:")
    for name, s in summary_by_strategy.items():
        print(f"  {name:12s} time={s['avg_processing_time_ms']:.3f}ms  chunks={s['avg_chunk_count']:.1f}  "
              f"avg_size={s['avg_chunk_size_words']:.1f}w  context={s['avg_context_preservation']:.3f}  "
              f"retrieval={s['avg_retrieval_quality']:.3f}  mem={s['avg_memory_kb']:.1f}KB")

    return report


def build_recommendation(summary: dict) -> str:
    """Rank strategies with a simple weighted score and generate a text recommendation."""
    weights = {
        "avg_context_preservation": 0.35,
        "avg_retrieval_quality": 0.35,
        "speed_inverse": 0.15,
        "consistency_inverse": 0.15,
    }

    max_time = max(s["avg_processing_time_ms"] for s in summary.values()) or 1
    max_std = max(s["std_chunk_size_words"] for s in summary.values()) or 1

    scores = {}
    for name, s in summary.items():
        speed_score = 1 - (s["avg_processing_time_ms"] / max_time)
        consistency_score = 1 - (s["std_chunk_size_words"] / max_std)
        composite = (
            weights["avg_context_preservation"] * s["avg_context_preservation"]
            + weights["avg_retrieval_quality"] * s["avg_retrieval_quality"]
            + weights["speed_inverse"] * speed_score
            + weights["consistency_inverse"] * consistency_score
        )
        scores[name] = round(composite, 4)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    winner, winner_score = ranked[0]

    label_map = {"fixed_size": "Fixed-Size", "recursive": "Recursive", "semantic": "Semantic"}

    text = (
        f"Based on this benchmark, {label_map[winner]} chunking scored highest overall "
        f"(composite score {winner_score:.3f}), balancing context preservation, retrieval "
        f"quality, processing speed, and chunk-size consistency. "
    )

    if winner == "recursive":
        text += (
            "Recursive chunking is recommended as the default strategy for most RAG and "
            "semantic search applications: it respects paragraph and sentence boundaries, "
            "which keeps chunks semantically coherent, while remaining fast enough for "
            "large-scale ingestion pipelines. Fixed-size chunking is a reasonable fallback "
            "when raw processing speed matters more than context preservation (e.g. very "
            "large corpora with tight latency budgets), and semantic chunking is worth the "
            "extra computation for high-value document sets where retrieval precision is "
            "the top priority, such as legal or medical corpora."
        )
    elif winner == "semantic":
        text += (
            "Semantic chunking is recommended when retrieval precision is the top priority "
            "and the extra processing time is acceptable, since it groups content by topic "
            "shift rather than arbitrary size, producing chunks that are more internally "
            "coherent. Recursive chunking remains a strong, faster alternative for "
            "general-purpose pipelines, and fixed-size chunking is best reserved for "
            "scenarios prioritizing raw throughput over context quality."
        )
    else:
        text += (
            "Fixed-size chunking is recommended when raw throughput and predictable chunk "
            "sizing matter most, such as very large ingestion pipelines with tight latency "
            "budgets. For applications where answer quality in retrieval-augmented "
            "generation matters more than speed, recursive or semantic chunking are likely "
            "to produce better results despite the additional processing cost."
        )

    return text


if __name__ == "__main__":
    run_benchmark()
