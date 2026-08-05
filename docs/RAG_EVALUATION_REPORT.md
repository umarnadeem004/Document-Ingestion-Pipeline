# RAG Performance Evaluation Report

**Generated:** 2026-08-04 19:33:01 UTC

## Overview

End-to-end evaluation of the Advanced RAG pipeline on the sample document corpus.

## Pipeline Stages

- Query Rewrite
- Multi Query
- Hybrid Search Bm25 Vector
- Context Reranking
- Citation Generation
- Graph Rag Optional

## Full RAG Configuration Metrics

| Metric | Value |
|--------|-------|
| Mean Recall@5 | 0.9 |
| Mean MRR | 0.9 |
| Mean Latency (ms) | 1963.47 |
| P95 Latency (ms) | 2573.17 |

## Configuration Comparison

| Configuration | Recall@k | MRR | Latency (ms) |
|---------------|----------|-----|--------------|
| hybrid_only | 0.9 | 0.9 | 1108.88 |
| hybrid_multi_query | 0.9 | 0.9 | 542.43 |
| full_rag | 0.9 | 0.9 | 1963.47 |

## Per-Query Results (Full RAG)

| Query | Recall@k | MRR | Latency (ms) |
|-------|----------|-----|--------------|
| machine learning supervised unsupervised reinforce… | 1.0 | 1.0 | 1683.26 |
| how does the water cycle evaporation precipitation… | 1.0 | 1.0 | 2348.03 |
| renewable energy storage batteries grid… | 1.0 | 1.0 | 1701.32 |
| cybersecurity encryption authentication threats… | 1.0 | 1.0 | 2268.4 |
| climate change greenhouse gas emissions warming… | 0.0 | 0.0 | 1425.66 |
| neural networks deep learning backpropagation… | 1.0 | 1.0 | 1634.65 |
| blockchain decentralized ledger cryptocurrency… | 1.0 | 1.0 | 1652.38 |
| nutrition macronutrients vitamins minerals diet… | 1.0 | 1.0 | 2541.34 |
| astrophysics stars galaxies universe cosmology… | 1.0 | 1.0 | 1806.46 |
| financial markets stocks bonds diversification… | 1.0 | 1.0 | 2573.17 |

*Evaluation completed in 241.43s*