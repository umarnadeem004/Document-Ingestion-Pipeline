# Week 6 — Fine-Tuning on Kaggle

Everything in this folder is what you need to upload — nothing else from the repo.

## What's here
- `week6_finetune_qwen25_qlora.ipynb` — the notebook: loads Qwen2.5-1.5B-Instruct in 4-bit, evaluates it "as-is" (base), fine-tunes it with LoRA on the QA data below, evaluates it again (fine-tuned), and writes a base-vs-fine-tuned comparison report.
- `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl` — the fine-tuning dataset, auto-generated from this project's own indexed documents (`backend/finetune/generate_dataset.py`). 120 examples total (93 answerable + 27 deliberately unanswerable, for measuring hallucination rate).

## Steps to run it

1. **Create a Kaggle Dataset** from the `data/` folder:
   - kaggle.com → Create → New Dataset → upload `train.jsonl`, `val.jsonl`, `test.jsonl` → give it any name (e.g. "week6-finetune-data") → Create.

2. **Create a new Notebook**:
   - kaggle.com → Create → New Notebook.
   - File → Import Notebook → upload `week6_finetune_qwen25_qlora.ipynb`.

3. **Attach the dataset**: in the notebook's right-hand panel, "Add Input" → select the dataset you created in step 1.

4. **Set the accelerator**: Notebook Settings (right panel, or the "..." menu) → Accelerator → **GPU T4 x2**. Do NOT use P100 — the notebook explains why in its first cell (bitsandbytes 4-bit quantization needs a GPU generation P100 doesn't have).

5. **Set Internet to On** (Notebook Settings) — needed to download the model from Hugging Face.

6. **Run the first cell (pip install), then restart the kernel** (Kernel menu → Restart, or the restart icon) before running anything else — the notebook pins exact library versions that need a fresh Python process to take effect. Then **Run All** (or run cells top to bottom, skipping the install cell the second time). Should take roughly 15–30 minutes total. You do **not** need to edit any paths — the notebook auto-detects your dataset's mounted folder under `/kaggle/input/` by searching for `train.jsonl`, whatever your Dataset happened to get named.

7. When it finishes, download from the notebook's **Output** tab:
   - `qwen25-qa-lora-adapter/` — the fine-tuned model (LoRA adapter weights)
   - `evaluation_report.json` and `evaluation_summary.md` — the base-vs-fine-tuned comparison report

8. **Share the results back in chat** (the `evaluation_summary.md` table, or just paste the printed output) — that's what we'll review together next.

## If something breaks
The notebook has inline comments for the most likely failure points (GPU type, bitsandbytes not detecting the GPU, library version drift, out-of-memory if you swap to a bigger model) — check the last markdown cell first ("Pitfalls & timing reference"), it's a quick triage checklist. If it's still stuck, paste the error output here.
