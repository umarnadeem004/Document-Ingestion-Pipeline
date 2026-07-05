# Language Support — English, Arabic, Urdu

The pipeline is built to handle English, Arabic, and Urdu (and will generally
work with any language for extraction/detection/duplicate-detection; sentence
splitting and OCR have explicit support for these three).

## What works today

| Capability | English | Arabic | Urdu |
|---|:---:|:---:|:---:|
| PDF / DOCX / HTML text extraction | ✅ | ✅ | ✅ |
| Language detection | ✅ | ✅ | ✅ |
| Text cleaning | ✅ | ✅ | ✅ |
| Duplicate detection (exact + near-duplicate) | ✅ | ✅ | ✅ |
| Fixed-size chunking | ✅ | ✅ | ✅ |
| Recursive chunking (sentence-boundary aware) | ✅ | ✅ | ✅ |
| Semantic chunking (topic-boundary aware) | ✅ | ✅ | ✅ |
| OCR — printed/Naskh-style script | ✅ (English) | ✅ (Arabic) | ✅ (Urdu in Naskh) |
| OCR — Urdu Nastaliq (calligraphic) script | n/a | n/a | ⚠️ limited |

This was verified by actually running Arabic and Urdu documents (DOCX, HTML, and scanned/OCR PDF) through the live API — see `sample_docs/arabic_climate_change.*` and `sample_docs/urdu_climate_change.docx`, which are also included in the 29-document benchmark corpus.

## What had to be fixed to get here

Three real gaps were found and fixed while adding Arabic/Urdu support:

1. **OCR language packs.** Tesseract ships with English only by default. `tesseract-ocr-ara` and `tesseract-ocr-urd` need to be installed (this is now automated in `run.sh`), and `extractors/ocr_extractor.py` runs OCR with a combined `eng+ara+urd` model so a scanned page in any of the three scripts (or a mix) is recognized correctly without knowing the language ahead of time.

2. **Sentence-boundary detection.** NLTK's Punkt tokenizer (used for Recursive and Semantic chunking) is trained on English/Latin-script punctuation and does not recognize the Urdu full stop `۔` or the Arabic question mark `؟` — it would treat an entire multi-sentence Urdu paragraph as a single "sentence," which breaks both chunk sizing and context-preservation. `chunking/recursive.py` now detects Arabic-script terminators and switches to a Unicode-aware regex splitter that covers `. ! ? ۔ ؟` for those cases, while still using Punkt (better at English abbreviations like "Dr.") for plain Latin-script text. `preprocessing/cleaner.py`'s sentence-count metric was updated the same way.

3. **Stopwords for TF-IDF-based scoring.** Semantic chunking and near-duplicate detection use TF-IDF cosine similarity; scikit-learn only ships a built-in English stopword list. `preprocessing/stopwords.py` adds small curated Arabic and Urdu stopword lists and a script-detection helper, so common function words (`و`, `في`, `کے`, `میں`, etc.) don't dilute the similarity signal for non-English documents the way leaving them in would.

A fourth, unrelated bug was also caught and fixed in the course of this testing: `chunk_recursive` could produce duplicate/overlapping chunks whenever a single sentence's length was close to the target chunk size (the sentence-overlap logic would flush, carry the same sentence forward, and immediately re-flush). This affected all languages, including English — it's fixed with a corrected sliding-window algorithm that guarantees forward progress on every iteration.

## Known limitation: Urdu Nastaliq OCR

Urdu is conventionally typeset in **Nastaliq**, a highly cursive, diagonal calligraphic style — most real-world scanned Urdu newspapers, books, and documents use it. Tesseract's `urd` model is trained primarily on **Naskh**-style (more upright, less overlapping) rendering. In direct testing:

- Arabic OCR (Naskh-style, as Arabic is normally printed): **exact match** on a test sentence, ~91% confidence on a scanned PDF.
- Urdu OCR on Naskh-rendered text: very close to exact (a few letter-form substitutions, e.g. `ی`/`ي`, `ہ`/`ه` — common Arabic/Urdu OCR confusions).
- Urdu OCR on Nastaliq-rendered text (the calligraphic style most real Urdu documents actually use): significantly degraded, garbled output.

This is a well-known, industry-wide limitation of open-source OCR (Nastaliq recognition is an active research problem, not a solved one) rather than something specific to this pipeline. If your Urdu source documents are scanned Nastaliq (e.g. scanned Urdu newspapers), OCR accuracy will be materially lower than for Arabic or Naskh-rendered Urdu — extraction from **digitally-produced** Urdu PDFs/DOCX/HTML (i.e. not scanned images) is unaffected by this, since no OCR is involved.

If Nastaliq OCR accuracy matters for your use case, the two realistic paths forward are: (1) sourcing text-layer PDFs/DOCX instead of scans where possible, or (2) integrating a specialized Nastaliq OCR model (this is a meaningfully larger effort than the general-purpose Tesseract setup used here, and out of scope for this project).

## Frontend display

Extracted text and chunk text panels use `unicode-bidi: plaintext` in the CSS so the browser applies the Unicode Bidirectional Algorithm per line/paragraph — Arabic and Urdu (right-to-left) content displays correctly aligned and ordered alongside English (left-to-right) content, including in documents that mix scripts.
