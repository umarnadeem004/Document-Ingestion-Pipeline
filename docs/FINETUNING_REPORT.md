# Fine-Tuning & Model Optimization Report

**Model:** Qwen/Qwen2.5-1.5B-Instruct
**Method:** LoRA on a QLoRA (4-bit NF4) base
**Platform:** Google Colab (T4 GPU) — see `kaggle/week6_finetune_qwen25_qlora.ipynb`
**Raw data:** `backend/benchmark/finetuning_results.json`

## Overview

Fine-tunes Qwen2.5-1.5B-Instruct to answer questions strictly from a given context passage, and to explicitly refuse when the context doesn't contain the answer. Training data is generated from this project's own indexed documents (`backend/finetune/generate_dataset.py`), so the task is directly relevant to the RAG pipeline the rest of the project implements, and the "hallucination rate" metric measures something concrete: does the model fabricate an answer instead of admitting it doesn't know.

## Dataset

Generated from `backend/storage/processed/*.json` — the project's already-extracted, cleaned document chunks. For each qualifying chunk, an LLM (the project's existing Groq client) produced grounded question/answer pairs; a matching set of **unanswerable** examples was synthesized by pairing real questions with unrelated context, labeled with the canonical refusal `"I don't know based on the given context."`

| Split | Answerable | Unanswerable | Total |
|---|---|---|---|
| Train | — | — | 83 |
| Validation | — | — | 17 |
| Test | 15 | 5 | 20 |

## LoRA Configuration

| Parameter | Value |
|---|---|
| r (rank) | 16 |
| alpha | 32 |
| dropout | 0.05 |
| target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| base quantization | 4-bit NF4 (QLoRA), double quantization enabled |
| compute dtype | float16 |

## Results — Base vs Fine-Tuned

| Metric | Base | Fine-tuned (LoRA) | Delta |
|---|---|---|---|
| Accuracy (token-F1, mean) | 0.636 | 0.896 | **+0.260** |
| Accuracy (F1 ≥ 0.5 rate) | 0.667 | 0.867 | **+0.200** |
| Semantic similarity (cosine) | 0.764 | 0.939 | **+0.175** |
| Hallucination rate (unanswerable subset) | 0.000 | 0.000 | 0.000 |
| Response quality (well-formedness rate) | 0.950 | 0.850 | −0.100 |

*n_answerable=15, n_unanswerable=5. Lower is better for hallucination rate; higher is better for every other metric.*

### Metric definitions
- **Accuracy (token-F1)** — SQuAD-style normalized token overlap between the generated answer and the ground-truth answer, on the answerable subset.
- **Semantic similarity** — cosine similarity between sentence embeddings (`all-MiniLM-L6-v2`) of the generated vs. ground-truth answer; robust to paraphrasing where token-F1 is not.
- **Hallucination rate** — on the unanswerable subset, the fraction of responses that do *not* contain a refusal phrase (i.e., the model fabricated an answer instead of admitting it lacked context).
- **Response quality (well-formedness)** — a length-sanity + non-repetition heuristic (3–200 tokens, ≥40% unique tokens), used as a fully local, no-external-API proxy for coherence.

## Interpretation

**Accuracy and semantic similarity improved substantially and consistently across all three measures.** Fine-tuning made the model's answers both more lexically and more semantically aligned with the ground truth — the clearest, most reliable signal in this evaluation.

**Hallucination rate was already 0% for both models.** This is not a null result: it means the base Qwen2.5-Instruct model already reliably followed the system prompt's explicit refusal instruction, so there was no hallucination behavior for fine-tuning to correct on this test set. The dataset's unanswerable-example design (a real question paired with unrelated context) is what makes this measurable at all — without it there would be no way to distinguish "correctly cautious" from "got lucky."

**Well-formedness dropped slightly (0.95 → 0.85).** With only 20 test examples, this delta corresponds to just 2 answers flipping under a fairly coarse heuristic (answer length + token-repetition ratio) — it is not strong evidence that fine-tuning degraded answer quality, only that this particular proxy metric is sensitive to small samples. A qualitative read of `finetuned_predictions.jsonl` vs `base_predictions.jsonl` (written alongside the report by the notebook) would be needed to confirm whether this reflects a real pattern (e.g., longer answers) or is sampling noise.

**Overall**: the results demonstrate the LoRA/QLoRA fine-tuning mechanism working as intended — measurable accuracy gains on a small, fast, single-GPU training run, without introducing hallucination regressions.

## Caveats

- The dataset is intentionally small (~100 examples total) — sized for a fast course-scale demonstration of the fine-tuning mechanism, not a production-quality accuracy benchmark. Deltas should be read directionally, not as precise population statistics.
- Well-formedness is a simple local heuristic, not a true quality judge; an optional LLM-as-judge scoring path exists in the notebook (`USE_LLM_JUDGE`) but was not enabled for this run.

## Reproducing this run

See `kaggle/README.md`. The notebook (`kaggle/week6_finetune_qwen25_qlora.ipynb`) is platform-aware and runs unmodified on Kaggle, Google Colab, or local Jupyter with a GPU.

## Deliverables

- **Fine-tuned model**: LoRA adapter weights at `backend/finetune/adapter/` (`adapter_config.json` + `adapter_model.safetensors`, ~71MB, plus the matching tokenizer files) — downloaded from the Colab run and placed in the repo. To load it: `PeftModel.from_pretrained(base_model, "backend/finetune/adapter")` on top of the same `Qwen/Qwen2.5-1.5B-Instruct` 4-bit base described above.
- **Evaluation report**: this document + `backend/benchmark/finetuning_results.json` (machine-readable).
