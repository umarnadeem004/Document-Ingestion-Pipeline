# Embedding & Vector Database Benchmark Report

**Corpus:** Recursive chunks built from all documents in `sample_docs/` (PDF, DOCX, HTML, and scanned/OCR PDF), using the same chunking defaults as the main pipeline (200-word target, 300-word max). The benchmark reuses extracted text from the ingestion pipeline rather than re-chunking from scratch with different settings.

**Query set:** 10 labeled queries constructed from document topics (machine learning, water cycle, renewable energy, cybersecurity, climate change including Arabic/Urdu variants, neural networks, blockchain, nutrition, astrophysics, financial markets). Each query is paired with substring markers that identify relevant chunks in the corpus for Recall@k and Precision@k scoring.

**Method:** For each embedding-model × vector-DB combination, the runner:

1. Embeds all corpus chunks with the model (passage prefix where required by E5/BGE/Instructor conventions).
2. Indexes normalized vectors in the vector DB.
3. Embeds each query (with query prefix / instruction where applicable) and retrieves top-k=5 neighbors.
4. Measures average query latency (ms), Recall@5, Precision@5, peak process memory (tracemalloc), and index build time.

Reproduce with:

```bash
cd backend/benchmark
python3 embedding_benchmark_runner.py
```

## Models compared

| Model | Backend | Dimension | Notes |
|---|---|---:|---|
| BGE-Large | `BAAI/bge-large-en-v1.5` via sentence-transformers | 1024 | Query prefix per BGE retrieval guidance |
| E5-Large | `intfloat/e5-large-v2` | 1024 | `query:` / `passage:` prefixes |
| Instructor-XL | `hkunlp/instructor-xl` | 768 | Instruction-prefixed pairs |
| OpenAI Embeddings | `text-embedding-3-small` | 1536 | **Optional** — skipped when `OPENAI_API_KEY` is unset |

## Vector databases compared

| DB | Implementation | Notes |
|---|---|---|
| FAISS | `IndexFlatIP` (cosine via normalized vectors) | Fastest in-memory flat index |
| Chroma | Embedded ephemeral client | Convenient prototyping store |
| Milvus | Milvus Lite (`pymilvus.MilvusClient`) | Skips gracefully if Milvus Lite unavailable |

## Metrics

- **Recall@k** — fraction of labeled relevant chunks found in the top-k results, averaged over queries.
- **Precision@k** — fraction of top-k results that are labeled relevant, averaged over queries.
- **Query latency** — mean wall-clock time per query after indexing (ms).
- **Memory** — peak Python heap during embed + index + query (KB, via `tracemalloc`).

Full numeric results are in `backend/benchmark/embedding_benchmark_results.json` and render live in the app's **Embedding Benchmark** tab after running the script.

## Recommendation

See the `recommendation` field in `embedding_benchmark_results.json` for the composite-ranked winner on this corpus. In general:

- **BGE-Large + FAISS** is a strong default for English-centric RAG: high retrieval quality with minimal infrastructure.
- **E5-Large** is comparable with slightly different prefix conventions — worth A/B testing on your domain.
- **Chroma** simplifies persistence and metadata filtering during prototyping at some latency cost vs FAISS.
- **Milvus Lite** is the migration path when you outgrow in-process indexes and need a standalone Milvus cluster later.

## Caveats

- Labeled queries are synthetic (keyword/slug matching), not human-judged relevance labels — treat Recall/Precision as relative rankings across combos, not absolute production metrics.
- Local models (BGE, E5, Instructor-XL) download from HuggingFace on first run; ensure network access and sufficient disk/RAM.
- OpenAI embeddings require a valid API key and incur per-token cost.
- Instructor-XL is the slowest and largest local model; use it when retrieval quality gains justify the cost.
