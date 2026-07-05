# Benchmark Report — Chunking Strategy Comparison

**Corpus:** 29 documents: 25 generated across all 4 supported ingestion paths (7 PDF, 6 DOCX, 6 HTML, 6 scanned/OCR PDF) covering 25 English topics (machine learning, cybersecurity, astrophysics, nutrition, finance, etc.), plus 4 additional multilingual documents (Arabic DOCX, Arabic HTML, Arabic scanned/OCR PDF, Urdu DOCX) added to validate cross-language support. Each document is ~150–350 words after cleaning.

**Method:** every document was run through extraction → cleaning, then chunked with all three strategies using their default production settings (fixed-size: 200 words / 30-word overlap; recursive: 200-word target / 300-word max; semantic: 60-word min / 300-word max, TF‑IDF similarity-based boundaries, with script-aware stopword lists for English/Arabic/Urdu). Metrics were measured per document and averaged. Reproduce with:

```bash
cd backend/benchmark
python3 generate_sample_docs.py
python3 benchmark_runner.py
```

## Results

| Metric | Fixed-Size | Recursive | Semantic |
|---|---:|---:|---:|
| Avg. processing time | 0.27 ms | 1.11 ms | 19.94 ms |
| Avg. chunk count / doc | 1.86 | 1.86 | 2.00 |
| Avg. chunk size (words) | 148.3 | 147.7 | 137.5 |
| Chunk-size std. dev (words) | 33.8 | 44.9 | 43.4 |
| Context preservation¹ | 0.569 | **0.966** | **0.966** |
| Retrieval quality² | 0.049 | 0.054 | **0.133** |
| Peak memory | 18.2 KB | 15.1 KB | 38.3 KB |

¹ *Context preservation* — fraction of generated chunks that end on a clean sentence boundary (`.`, `!`, `?`, and the Arabic/Urdu equivalents `۔` `؟`), rather than being cut off mid-sentence. A score of 1.0 means no chunk ever splits a sentence in half.

² *Retrieval quality* — average intra-chunk semantic coherence, measured as the mean pairwise TF‑IDF cosine similarity between the sentences inside each chunk (using script-appropriate stopword lists for English, Arabic, and Urdu). Higher coherence means a chunk stays "on topic" internally, which tends to correlate with more precise embeddings and better top‑k retrieval in a RAG pipeline.

## Reading the results

- **Fixed-Size** is by far the cheapest to compute (sub-millisecond) and produces the most tightly-controlled chunk sizes on paper, but it pays for that speed with the lowest context-preservation score (0.57) — on this corpus, over 40% of its chunks cut a sentence in half at the boundary, and it has the weakest retrieval-quality score of the three.
- **Recursive** matches Semantic's context-preservation score (0.966 — both strategies almost never break a sentence) while running roughly 18x faster than Semantic and using the least memory of the three strategies. Its retrieval-quality score is only marginally ahead of Fixed-Size, because it groups sentences by *size budget* rather than *topic*, so a chunk can still straddle two different sub-topics as long as it respects sentence boundaries.
- **Semantic** produces the best retrieval-quality score by a clear margin (0.133 vs. ~0.05), because chunk boundaries are chosen where the topic actually shifts rather than where an arbitrary word count is hit. That comes at a real cost: ~18x slower than Recursive and ~73x slower than Fixed-Size, plus roughly 2.5x the memory footprint, on these document sizes.
- Chunk-size **consistency** (lower std. dev is more consistent) favors Fixed-Size, as expected — it's the only strategy explicitly targeting a fixed size. Recursive and Semantic both allow natural variation to respect sentence/topic boundaries, which is a reasonable trade-off against split-sentence chunks.
- Including Arabic and Urdu documents in the corpus did not change the overall ranking — all three strategies handled the multilingual documents without errors, and Recursive/Semantic's sentence-boundary logic correctly recognized Arabic/Urdu sentence-final punctuation (`۔` `؟`) alongside Latin punctuation, so their context-preservation advantage held across languages, not just English.

## Recommendation

> Based on this benchmark, **Recursive chunking** scored highest overall (composite score 0.498 — weighted 35% context preservation, 35% retrieval quality, 15% speed, 15% size consistency), balancing context preservation, retrieval quality, processing speed, and chunk-size consistency.
>
> **Recursive chunking is recommended as the default strategy** for most RAG and semantic search applications: it respects paragraph and sentence boundaries, which keeps chunks semantically coherent, while remaining fast enough for large-scale ingestion pipelines.
>
> **Fixed-size chunking** is a reasonable fallback when raw processing speed matters more than context preservation — for example, very large corpora with tight latency budgets where the retrieval degradation from occasional split sentences is an acceptable trade.
>
> **Semantic chunking** is worth the extra computation for high-value document sets where retrieval precision is the top priority, such as legal, medical, or other domains where pulling a topically coherent passage matters more than ingestion throughput.

## Caveats

- This corpus is intentionally short-to-medium length (~150–350 words/doc) so that all three strategies still had to make real chunking decisions; on much longer documents, Semantic's relative time cost typically shrinks as a share of total pipeline time (extraction/OCR dominates), while its retrieval-quality advantage tends to persist or grow.
- "Retrieval quality" here is a TF‑IDF-based *proxy* metric (intra-chunk coherence), not an end-to-end retrieval eval against real user queries with labeled relevant passages. It's a reasonable, fast, dependency-light stand-in, but a production evaluation should also run actual queries against an embedding index built from each strategy's chunks and measure top‑k recall/precision against a labeled query set.
- All three strategies were run with one fixed configuration each; tuning chunk-size targets, overlap, or the semantic similarity threshold per use case will shift these numbers.
- The multilingual documents in this corpus are a small sample (4 of 29); they're included to validate correctness (no crashes, correct sentence-boundary handling, correct language detection) rather than to draw statistically strong conclusions about strategy performance specifically on Arabic/Urdu text. See `docs/LANGUAGE_SUPPORT.md` for a focused write-up of multilingual support and its current limits (in particular, OCR accuracy on stylized Urdu Nastaliq script).

Full per-document results are available in `backend/benchmark/benchmark_results.json`, and the same data renders live in the app's **Benchmark** tab.
