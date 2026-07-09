# Embedding Benchmark — Simple Guide

This document explains what the **Embedding Benchmark** tab in the app does, and what the numbers on screen actually mean.

---

## Where this fits in the project

The full pipeline does this:

1. **Upload** a document (PDF, Word, HTML, etc.)
2. **Extract** text and **chunk** it into smaller pieces
3. **Embed** each chunk into a number vector (so similar text sits close together in math space)
4. **Store** those vectors in a vector database
5. When a user **asks a question**, embed the question and **search** for the closest chunks — that's retrieval for RAG (Retrieval-Augmented Generation)

The **Embedding Benchmark** tab tests step 3 and 4: *which embedding model + which vector database works best for finding the right chunks?*

---

## What we ran

We took **26 sample documents** from `sample_docs/`, split them into **41 chunks** using the recursive chunking strategy, then ran **10 test questions** against that corpus.

For each combination we tried:

- **Embedding model** — turns text into vectors (we ran **BGE-Large**; E5 and Instructor-XL need more RAM to download)
- **Vector database** — stores vectors and finds the nearest matches (**FAISS** and **Chroma** worked; **Milvus** was skipped — missing `milvus-lite`)

So the dashboard answers: *"If I use BGE-Large to embed my chunks, is FAISS or Chroma better at finding the right ones?"*

---

## What each column means

| Column | In simple words |
|--------|-----------------|
| **Embedding Model** | The AI model that converts text → numbers. Different models capture meaning differently. |
| **Vector DB** | Where those number-vectors are stored and searched. |
| **DIM** | Vector size (e.g. 1024 numbers per chunk). Bigger isn't always better — it's just the model's design. |
| **Recall@5** | Of all the chunks that *should* match a question, how many did we find in the top 5 results? **0.875 = 87.5%** — pretty good. |
| **Precision@5** | Of the 5 chunks we returned, how many were actually relevant? **0.35 = 35%** — some noise in the results, normal for a small test set. |
| **Query Latency (ms)** | How fast a search takes after indexing. Lower = faster. FAISS was ~0.65 ms; Chroma was ~8.7 ms. |
| **Index Time (ms)** | How long it took to build the search index once. One-time cost at startup. |
| **Memory (KB)** | RAM used during the test. FAISS used ~4 MB; Chroma used ~16 MB. |

---

## Our results (summary)

| Combo | Recall@5 | Speed | Memory |
|-------|----------|-------|--------|
| BGE-Large + **FAISS** | 0.875 | Fastest (~0.3 ms) | Lowest (~4 MB) |
| BGE-Large + **Chroma** | 0.875 | Medium (~5–9 ms) | Higher (~16 MB) |
| BGE-Large + **Milvus** | 0.875 | Slowest (~555 ms) | Similar recall, higher latency on small corpus |

**Bottom line:** All three vector DBs found the same relevant chunks (same recall). **FAISS is fastest and lightest** for this small test. Milvus works but is much slower on a tiny 41-chunk corpus — it shines more at larger scale.

---

## How to read the recommendation box

The app picks a winner using a mix of:

- retrieval quality (recall + precision)
- search speed
- memory usage

It's a **lab test on sample docs**, not a guarantee for your real documents. Use it to compare options, not as a final production decision.

---

## What is still missing from a full benchmark

Our run was **partial** because of RAM limits on the machine:

- **E5-Large** and **Instructor-XL** — not tested yet (large model downloads)
- **Milvus** — now tested (needs `pip install milvus-lite`)
- **7 scanned PDFs** — skipped (Tesseract OCR not set up on Windows)

A full run compares 3 models × 3 databases = 9 combinations. We completed **3 of 9** (BGE-Large × FAISS, Chroma, Milvus).

---

## One-sentence takeaway

The Embedding Benchmark checks whether your system can **find the right document chunks when you ask a question** — and whether it can do that **fast enough** with **reasonable memory**, so you know which embedding model and vector DB to use in production.
