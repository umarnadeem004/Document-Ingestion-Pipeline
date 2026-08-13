"""Generates a QA fine-tuning dataset from this project's own indexed documents.

Reads the already-extracted, cleaned chunks in backend/storage/processed/*.json
(no re-parsing of PDFs/DOCX needed), asks the project's existing LLM client to
generate grounded question/answer pairs per chunk, and synthesizes deliberately
unanswerable examples (a real question paired with unrelated context) so a model
fine-tuned on this data can be scored on hallucination rate: does it correctly
refuse when the given context doesn't contain the answer.

Output: train.jsonl / val.jsonl / test.jsonl, each row shaped
{"instruction": str, "context": str, "output": str, "is_answerable": bool}

Usage:
    python -m finetune.generate_dataset
    python -m finetune.generate_dataset --include-non-latin --max-chunks-per-doc 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "storage", "processed")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
REFUSAL_ANSWER = "I don't know based on the given context."

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _load_dotenv() -> None:
    """Same minimal loader app.py uses, duplicated here since this script runs
    standalone (importing app.py would spin up the FastAPI app unnecessarily)."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "..", ".env"),
        os.path.join(os.path.dirname(__file__), "..", ".env"),
    ]
    for path in candidates:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'").strip('"')
                if key and key not in os.environ:
                    os.environ[key] = value
        break


def _is_mostly_latin(text: str, threshold: float = 0.7) -> bool:
    """True if `text` is mostly ASCII Latin letters. Note: U+0000-U+1FFF (< 0x2000)
    is NOT a valid Latin-only test - it also includes Arabic (U+0600s), Hebrew,
    Cyrillic, and Greek. Check ASCII letters specifically instead."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    latin = sum(1 for c in letters if c.isascii())
    return (latin / len(letters)) >= threshold


def _load_candidate_chunks(max_chunks_per_doc: int, min_words: int, include_non_latin: bool) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(PROCESSED_DIR, "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        chunks = doc.get("chunks", {}).get("recursive") or doc.get("chunks", {}).get("fixed_size") or []
        picked = 0
        for chunk in chunks:
            if picked >= max_chunks_per_doc:
                break
            text = (chunk.get("text") or "").strip()
            if chunk.get("word_count", 0) < min_words:
                continue
            if not include_non_latin and not _is_mostly_latin(text):
                continue
            candidates.append({
                "document_id": doc.get("document_id"),
                "document_name": doc.get("filename"),
                "chunk_id": chunk.get("chunk_id"),
                "text": text,
            })
            picked += 1
    return candidates


def _extract_json_array(text: str) -> Optional[list]:
    match = _JSON_ARRAY_RE.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None


def _generate_qa_for_chunk(client, model: str, chunk_text: str, qa_per_chunk: int) -> List[Dict[str, str]]:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Generate exactly {qa_per_chunk} question-answer pairs strictly grounded in "
                        "the given passage. Each answer must be fully supported by the passage alone "
                        "(1-3 sentences, no outside knowledge). Respond with ONLY a JSON array: "
                        '[{"question": "...", "answer": "..."}, ...]'
                    ),
                },
                {"role": "user", "content": chunk_text[:2000]},
            ],
            temperature=0.4,
            max_tokens=400,
        )
        text = (response.choices[0].message.content or "").strip()
        data = _extract_json_array(text)
        if not data:
            return []
        return [
            {"question": str(item["question"]).strip(), "answer": str(item["answer"]).strip()}
            for item in data
            if isinstance(item, dict) and item.get("question") and item.get("answer")
        ]
    except Exception as exc:
        print(f"  [warn] QA generation failed for a chunk: {type(exc).__name__}: {exc}")
        return []


def _split(items: List[dict], train_ratio: float, val_ratio: float) -> Dict[str, List[dict]]:
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-chunks-per-doc", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=30)
    parser.add_argument("--qa-per-chunk", type=int, default=2)
    parser.add_argument("--unanswerable-ratio", type=float, default=0.3,
                         help="Fraction of answerable examples to also produce as unanswerable pairs.")
    parser.add_argument("--include-non-latin", action="store_true",
                         help="Include chunks that aren't primarily Latin-script (e.g. Arabic PDFs with noisier OCR text).")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    _load_dotenv()

    from rag.llm_client import get_llm_client

    client, model, provider = get_llm_client()
    if client is None:
        print("ERROR: no LLM API key configured (GROQ_API_KEY / OPENAI_API_KEY / XAI_API_KEY). Aborting.")
        return

    print(f"Using LLM provider: {provider} ({model})")

    chunks = _load_candidate_chunks(args.max_chunks_per_doc, args.min_words, args.include_non_latin)
    print(f"Found {len(chunks)} candidate chunks across the indexed documents.")
    if not chunks:
        print("No candidate chunks found — nothing to generate. Have documents been uploaded/processed yet?")
        return

    answerable: List[dict] = []
    t0 = time.time()
    for i, chunk in enumerate(chunks, start=1):
        pairs = _generate_qa_for_chunk(client, model, chunk["text"], args.qa_per_chunk)
        for pair in pairs:
            answerable.append({
                "instruction": pair["question"],
                "context": chunk["text"],
                "output": pair["answer"],
                "is_answerable": True,
                "source_document": chunk["document_name"],
            })
        if i % 5 == 0 or i == len(chunks):
            print(f"  [{i}/{len(chunks)}] chunks processed, {len(answerable)} QA pairs so far...")

    print(f"Generated {len(answerable)} answerable QA pairs in {time.time() - t0:.1f}s.")
    if not answerable:
        print("No QA pairs were generated — aborting before writing empty splits.")
        return

    # Unanswerable examples: pair a real question with a different chunk's context.
    n_unanswerable = int(len(answerable) * args.unanswerable_ratio)
    unanswerable: List[dict] = []
    if n_unanswerable and len(chunks) > 1:
        sample_pool = random.sample(answerable, min(n_unanswerable, len(answerable)))
        for row in sample_pool:
            other_chunks = [c for c in chunks if c["text"] != row["context"]]
            if not other_chunks:
                continue
            wrong_chunk = random.choice(other_chunks)
            unanswerable.append({
                "instruction": row["instruction"],
                "context": wrong_chunk["text"],
                "output": REFUSAL_ANSWER,
                "is_answerable": False,
                "source_document": wrong_chunk["document_name"],
            })

    print(f"Generated {len(unanswerable)} unanswerable examples.")

    random.shuffle(answerable)
    random.shuffle(unanswerable)
    ans_splits = _split(answerable, args.train_ratio, args.val_ratio)
    unans_splits = _split(unanswerable, args.train_ratio, args.val_ratio)

    os.makedirs(args.output_dir, exist_ok=True)
    totals = {}
    for split_name in ("train", "val", "test"):
        rows = ans_splits[split_name] + unans_splits[split_name]
        random.shuffle(rows)
        out_path = os.path.join(args.output_dir, f"{split_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        totals[split_name] = len(rows)
        print(f"Wrote {len(rows)} rows to {out_path}")

    print("\nSummary:")
    print(json.dumps({
        "total_examples": len(answerable) + len(unanswerable),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "splits": totals,
    }, indent=2))


if __name__ == "__main__":
    main()
