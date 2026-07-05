"""
PDF text extraction module.

Uses pdfplumber as the primary extraction engine (best layout fidelity),
falling back to PyMuPDF (fitz) if pdfplumber fails to produce output.
Also exposes a helper to detect whether a PDF is "scanned" (i.e. image-only,
with little or no embedded text layer) so the pipeline can route it to OCR.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import List

import pdfplumber
import fitz  # PyMuPDF

# PDFs with custom/legacy fonts often expose unmapped glyph IDs as "(cid:123)"
# instead of real Unicode — common with Urdu/Arabic documents saved without
# a proper ToUnicode CMap. OCR is the reliable fallback for these.
_CID_PATTERN = re.compile(r"\(cid:\d+\)", re.IGNORECASE)


@dataclass
class PageResult:
    page_number: int
    text: str
    char_count: int = field(init=False)

    def __post_init__(self):
        self.char_count = len(self.text or "")


@dataclass
class PDFExtractionResult:
    text: str
    pages: List[PageResult]
    num_pages: int
    is_scanned: bool
    needs_ocr: bool
    engine_used: str


def _extract_with_pdfplumber(file_bytes: bytes) -> List[PageResult]:
    pages = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append(PageResult(page_number=i, text=text))
    return pages


def _extract_with_pymupdf(file_bytes: bytes) -> List[PageResult]:
    pages = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for i in range(len(doc)):
        text = doc[i].get_text("text") or ""
        pages.append(PageResult(page_number=i + 1, text=text))
    doc.close()
    return pages


def is_scanned_pdf(pages: List[PageResult], min_chars_per_page: int = 20) -> bool:
    """
    Heuristic: if the average extractable characters per page is very low,
    the PDF almost certainly has no embedded text layer and is image-based
    (i.e. a scanned document requiring OCR).
    """
    if not pages:
        return True
    total_chars = sum(p.char_count for p in pages)
    avg_chars = total_chars / len(pages)
    return avg_chars < min_chars_per_page


def has_broken_text_encoding(text: str, min_chars: int = 50) -> bool:
    """
    Detect PDFs whose embedded text layer uses unmapped CID glyph placeholders
    instead of readable Unicode (typical of Urdu/Arabic PDFs with missing
    ToUnicode maps). Such PDFs look "text-rich" to the scanned heuristic but
    produce garbage like "(cid:236)1(cid:228)...".
    """
    if not text or len(text.strip()) < min_chars:
        return False

    cid_matches = _CID_PATTERN.findall(text)
    if not cid_matches:
        return False

    cid_chars = sum(len(m) for m in cid_matches)
    if cid_chars / len(text) >= 0.04:
        return True

    tokens = text.split()
    if not tokens:
        return False
    cid_tokens = sum(1 for t in tokens if "(cid:" in t.lower())
    return cid_tokens / len(tokens) >= 0.15


def _arabic_script_char_count(text: str) -> int:
    """Count characters in Arabic/Urdu Unicode ranges."""
    count = 0
    for ch in text:
        o = ord(ch)
        if (
            0x0600 <= o <= 0x06FF
            or 0x0750 <= o <= 0x077F
            or 0xFB50 <= o <= 0xFDFF
            or 0xFE70 <= o <= 0xFEFF
        ):
            count += 1
    return count


def is_garbled_extraction(text: str, min_chars: int = 50) -> bool:
    """
    Detect unreadable PDF text layers — including CID placeholders *and*
    mis-mapped glyphs that decode to random Latin symbols (â, Ñ, Æ, Š, …)
    often one character per line.
    """
    if not text or len(text.strip()) < min_chars:
        return False

    if has_broken_text_encoding(text):
        return True

    letters = sum(1 for c in text if c.isalpha())
    if letters < 20:
        return False

    arabic_chars = _arabic_script_char_count(text)
    arabic_ratio = arabic_chars / letters

    # Mostly non-Latin-ASCII letters but almost zero Arabic script → bad font map
    non_ascii_letters = sum(1 for c in text if c.isalpha() and ord(c) > 127)
    if non_ascii_letters / letters > 0.25 and arabic_ratio < 0.05:
        return True

    # One/two-char lines dominate → per-glyph extraction with broken encoding
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 8:
        short_lines = sum(1 for ln in lines if len(ln) <= 2)
        if short_lines / len(lines) >= 0.45 and arabic_ratio < 0.05:
            return True

    return False


def extract_pdf_text(file_bytes: bytes) -> PDFExtractionResult:
    engine_used = "pdfplumber"
    try:
        pages = _extract_with_pdfplumber(file_bytes)
        if sum(p.char_count for p in pages) == 0:
            raise ValueError("pdfplumber produced no text, trying fallback")
    except Exception:
        pages = _extract_with_pymupdf(file_bytes)
        engine_used = "pymupdf"

    full_text = "\n\n".join(p.text for p in pages if p.text)
    scanned = is_scanned_pdf(pages)
    garbled = is_garbled_extraction(full_text)

    # Try PyMuPDF when pdfplumber yields garbage — only accept if actually readable.
    if garbled and engine_used == "pdfplumber":
        pymupdf_pages = _extract_with_pymupdf(file_bytes)
        pymupdf_text = "\n\n".join(p.text for p in pymupdf_pages if p.text)
        if pymupdf_text and not is_garbled_extraction(pymupdf_text):
            pages = pymupdf_pages
            full_text = pymupdf_text
            engine_used = "pymupdf"
            garbled = False
            scanned = is_scanned_pdf(pages)

    return PDFExtractionResult(
        text=full_text,
        pages=pages,
        num_pages=len(pages),
        is_scanned=scanned,
        needs_ocr=scanned or garbled,
        engine_used=engine_used,
    )
