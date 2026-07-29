# Ingest — Document Ingestion Pipeline

A multi-format document ingestion pipeline that extracts, cleans, and chunks
documents for use in RAG, semantic search, and question-answering systems —
with a full web UI for uploading files and inspecting results.

![formats](https://img.shields.io/badge/formats-PDF%20%7C%20DOCX%20%7C%20HTML%20%7C%20OCR-blue)
![branch](https://img.shields.io/badge/branch-Umar--AI-blue)
![sync](https://img.shields.io/badge/sync-dual--remote-green)
![commit](https://img.shields.io/badge/commit-test-lightgrey)

## What it does

1. **Ingests** PDF, DOCX, HTML, and scanned/image PDFs (via OCR), one file or many at once.
2. **Extracts** text using the right engine per format (pdfplumber/PyMuPDF for PDFs, python-docx for Word, BeautifulSoup for HTML, Tesseract OCR for scans) — scanned PDFs are auto-detected and routed to OCR automatically.
3. **Cleans** the text: normalizes whitespace, fixes hyphenated line-wraps, strips control characters, normalizes bullets.
4. **Detects language** and extracts metadata: document name, file type, page count, word/char/sentence counts, extraction engine, OCR confidence, content hash.
5. **Detects duplicates** against previously ingested documents using exact-file hash, exact-content hash, and TF‑IDF + shingle near-duplicate similarity.
6. **Chunks** the cleaned text three ways — Fixed-Size, Recursive, and Semantic — so you can compare them side by side.
7. **Serves** everything through a Document Upload API and a polished web UI.
8. **Benchmarks** the three chunking strategies across a 25-document corpus (PDF/DOCX/HTML/OCR) on speed, chunk shape, context preservation, retrieval quality, and memory.

## Quick start

```bash
cd Document-Ingestion-Pipeline
cp .env.example .env   # optional: set OPENAI_API_KEY for synthesized RAG answers
./run.sh
```

Then open **http://localhost:8000** in your browser. That's the whole UI — drag files onto the upload zone (or click to browse), pick which chunking strategies to run, and hit **Upload & Process**. Results, metadata, and chunks appear in the **Results** tab; ask questions under **RAG Query**; the pre-computed strategy comparison lives under **Chunk Benchmark** / **Embedding Benchmark**.

If `run.sh` can't install system packages (no sudo), install them yourself first:

```bash
sudo apt-get install -y tesseract-ocr poppler-utils
```

then re-run `./run.sh --no-install`.

### Windows quick start

```powershell
cd docpipeline
.\run_windows.ps1
```

This sets `HF_HOME` to `E:\hf-cache\huggingface` (models stay on E:, not C:), adds Tesseract to PATH, and starts the API on **http://localhost:8080**.

Hugging Face models (~19 GB) should live under `E:\hf-cache\huggingface\hub`. Copy `.env.example` values into your user environment if you run outside `run_windows.ps1`.

## Project structure

```
docpipeline/
├── run.sh                        # one-command startup
├── backend/
│   ├── app.py                    # FastAPI app: Document Upload API + static frontend
│   ├── requirements.txt
│   ├── extractors/               # format-specific text extraction
│   │   ├── pdf_extractor.py      # pdfplumber / PyMuPDF, scanned-PDF detection
│   │   ├── ocr_extractor.py      # Tesseract OCR for scanned PDFs & images
│   │   ├── docx_extractor.py     # python-docx
│   │   └── html_extractor.py     # BeautifulSoup
│   ├── preprocessing/
│   │   ├── cleaner.py            # whitespace/artifact cleanup
│   │   ├── language_detector.py  # langdetect wrapper
│   │   └── metadata_extractor.py # aggregate metadata + hashing
│   ├── dedup/
│   │   └── duplicate_detector.py # exact-file / exact-content / near-duplicate detection
│   ├── chunking/
│   │   ├── fixed_size.py         # fixed word-count windows with overlap
│   │   ├── recursive.py          # paragraph → sentence recursive packing
│   │   └── semantic.py           # TF-IDF similarity-based topic segmentation
│   ├── embeddings/               # embedding model wrappers (BGE, E5, Instructor, OpenAI)
│   │   ├── base.py               # common embed(list[str]) -> list[vector] interface
│   │   ├── local_models.py       # sentence-transformers models (BGE, E5, Instructor-XL)
│   │   └── openai_embedder.py    # OpenAI embeddings (optional, needs OPENAI_API_KEY)
│   ├── vectordb/                 # vector database wrappers (FAISS, Chroma, Milvus Lite)
│   │   ├── base.py               # common index/query interface
│   │   ├── faiss_db.py
│   │   ├── chroma_db.py
│   │   └── milvus_db.py
│   ├── benchmark/
│   │   ├── generate_sample_docs.py        # generates the 25-document benchmark corpus
│   │   ├── benchmark_runner.py            # chunking strategy benchmark
│   │   ├── embedding_benchmark_runner.py  # embedding × vector-DB benchmark
│   │   ├── benchmark_results.json         # chunking report (served by the API)
│   │   └── embedding_benchmark_results.json  # embedding report (served by the API)
│   └── storage/
│       ├── uploads/               # persisted upload files (one per ingested document)
│       └── db/document_registry.json  # duplicate-detection registry
├── tools/
│   └── ocr-env/                   # bundled tesseract (auto-installed by run.sh when sudo unavailable)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── sample_docs/                   # 25+ generated benchmark documents
└── docs/
    ├── README.md                  # (this file, mirrored)
    ├── BENCHMARK_REPORT.md        # chunking strategy benchmark write-up
    └── EMBEDDING_BENCHMARK_REPORT.md  # embedding × vector-DB benchmark write-up
```

## Document Upload API

`POST /api/upload` — multipart form upload, field name `files` (repeatable for multiple files). Optional query param `strategies` (comma-separated: `fixed_size,recursive,semantic`, defaults to all three).

```bash
curl -X POST "http://localhost:8000/api/upload?strategies=fixed_size,recursive,semantic" \
  -F "files=@report.pdf" \
  -F "files=@notes.docx" \
  -F "files=@page.html"
```

Response shape:

```jsonc
{
  "processed_count": 2,
  "error_count": 0,
  "results": [
    {
      "document_id": "…uuid…",
      "filename": "report.pdf",
      "extracted_text": "…cleaned full text…",
      "metadata": {
        "file_type": "pdf", "num_pages": 4, "word_count": 812,
        "language_name": "English", "is_scanned_document": false,
        "extraction_engine": "pdfplumber", "content_hash": "…", "file_hash": "…", "…": "…"
      },
      "duplicate_check": { "is_duplicate": false, "duplicate_type": null, "similarity_score": 0.0, "…": "…" },
      "chunks": {
        "fixed_size": [ { "chunk_id": "fixed-0", "text": "…", "word_count": 200, "…": "…" } ],
        "recursive":  [ /* … */ ],
        "semantic":   [ /* … */ ]
      },
      "timings_seconds": { "extraction": 0.04, "cleaning": 0.001, "chunking": { "fixed_size": 0.001, "…": "…" }, "total": 0.09 }
    }
  ],
  "errors": []
}
```

Other endpoints:
- `GET /api/health` — health check
- `GET /api/documents` — list documents registered for duplicate detection
- `DELETE /api/documents` — clear the entire duplicate-detection registry
- `DELETE /api/documents/{document_id}` — remove a single ingested document from the registry and delete its stored upload file
- `GET /api/benchmark/report` — the pre-computed chunking-strategy benchmark
- `GET /api/benchmark/embedding-report` — the embedding-model × vector-DB benchmark (see below)

## Chunking strategies

| Strategy | How it works | Strength | Weakness |
|---|---|---|---|
| **Fixed-Size** | Splits text into fixed windows of words (default 200 words, 30-word overlap) | Fast, predictable chunk size, trivial to reason about | Ignores sentence/paragraph boundaries — can cut mid-sentence |
| **Recursive** | Splits by paragraph, then sentence, greedily packing sentences up to a target word budget with sentence-level overlap | Preserves grammatical/paragraph structure, still fast | Chunk size varies somewhat more than fixed-size |
| **Semantic** | Embeds sentences with TF-IDF, measures consecutive-sentence cosine similarity, and starts a new chunk wherever similarity drops (a topic shift), within min/max size guardrails | Chunks stay topically focused, best for retrieval precision | Slowest of the three; still bounded by TF-IDF's local, no-external-model design |

See `docs/BENCHMARK_REPORT.md` for the full comparison across 25 documents, and the in-app **Benchmark** tab for a live view of the same data.

## Multilingual support (English, Arabic, Urdu)

The pipeline explicitly supports English, Arabic, and Urdu end-to-end (extraction, language detection, cleaning, duplicate detection, and all three chunkers), including OCR on scanned Arabic/Urdu PDFs. See **`docs/LANGUAGE_SUPPORT.md`** for what was verified, what had to be fixed to make it work correctly, and one known limitation (Urdu Nastaliq-script OCR accuracy).

## Duplicate detection

Three tiers are checked, in order, against a persistent JSON-backed registry (`backend/storage/db/document_registry.json`):

1. **Exact file** — identical raw file bytes (SHA-256 of the file).
2. **Exact content** — identical normalized text (SHA-256 of whitespace-normalized, lower-cased text) — catches the same content re-saved in a different format.
3. **Near-duplicate** — TF-IDF cosine similarity + 5-gram Jaccard shingling against previously seen documents, flagged above a 0.90 combined-similarity threshold — catches lightly edited/re-exported versions.

## Re-running the benchmarks

**Chunking strategy benchmark:**
```bash
cd backend/benchmark
python3 generate_sample_docs.py   # (re)generate the 25-document corpus in /sample_docs
python3 benchmark_runner.py       # process every doc through all 3 strategies, write benchmark_results.json
```

**Embedding × vector-DB benchmark:**
```bash
cd backend/benchmark
EMBEDDING_DEVICE=cpu python3 embedding_benchmark_runner.py   # writes embedding_benchmark_results.json
```

Set `OPENAI_API_KEY` in the environment to include OpenAI embeddings in the run; without it, that model is skipped gracefully.

The frontend **Chunk Benchmark** tab reads from `benchmark_results.json`; the **Embedding Benchmark** tab reads from `embedding_benchmark_results.json`. Re-running either script updates the UI on next page load.

## Notes on the OCR path

Scanned PDFs are auto-detected: if a PDF's embedded text layer yields fewer than ~20 characters per page on average, the pipeline treats it as image-based and re-routes the file through `pdf2image` (rendering each page at 300 DPI) and then Tesseract OCR, reporting an average OCR confidence score in the metadata. Standalone images (PNG/JPG/TIFF/BMP) are OCR'd directly.

If system `tesseract` is not on PATH, the pipeline falls back to a bundled install at `tools/ocr-env/` (created automatically by `run.sh` via micromamba when `sudo` is unavailable).

## Requirements

- Python 3.10+
- System packages: `tesseract-ocr`, `poppler-utils`, plus `tesseract-ocr-ara` and `tesseract-ocr-urd` for Arabic/Urdu OCR (all installed automatically by `run.sh` when possible)
- See `backend/requirements.txt` for Python packages

## Advanced RAG System

The pipeline extends into a full retrieval-augmented generation stack:

| Stage | Module | Description |
|-------|--------|-------------|
| Query rewriting | `backend/rag/query_rewriter.py` | Expands abbreviations; optional LLM rewrite when `OPENAI_API_KEY` is set |
| Multi-query retrieval | `backend/rag/multi_query.py` | Generates diverse query variants for broader recall |
| Hybrid search | `backend/rag/hybrid_search.py` | BM25 + dense vector search fused with Reciprocal Rank Fusion |
| Context reranking | `backend/rag/reranker.py` | Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| Citation generation | `backend/rag/citations.py` | Source excerpts with document references |
| Graph RAG (optional) | `backend/rag/graph_rag.py` | Entity co-occurrence graph for chunk expansion |

### RAG API

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/rag/stats` | GET | Index statistics |
| `/api/rag/index` | POST | Index a document by `document_id` |
| `/api/rag/index/all` | POST | Index all registered documents |
| `/api/rag/query` | POST | End-to-end RAG query |
| `/api/rag/evaluate` | POST | Run performance evaluation |
| `/api/rag/eval/report` | GET | Latest evaluation JSON |

Uploads auto-index into the RAG store when `index_rag=true` (default). If the index stays empty, use **Index all uploaded documents** on the RAG Query tab. Evaluation writes to an isolated `storage/rag_eval/` store so it does not wipe the live chat index.

```bash
curl -X POST "http://localhost:8000/api/rag/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "How does machine learning work?", "use_llm": true, "use_graph_rag": false}'
```

### RAG evaluation

```bash
cd backend
python -m rag.evaluation
```

Writes `backend/benchmark/rag_evaluation_results.json` and `docs/RAG_EVALUATION_REPORT.md`.
