"""
OCR extraction module for scanned PDFs (and images).

Converts each PDF page to a high-resolution image using pdf2image (backed
by poppler's pdftoppm) and then runs Tesseract OCR on each page image.

Runs Tesseract with a multi-language model (English + Arabic + Urdu by
default) so a single OCR pass can correctly recognize documents in any of
these scripts, including mixed-language pages. Requires the corresponding
tessdata language packs to be installed (tesseract-ocr-ara, tesseract-ocr-urd
on Debian/Ubuntu) - see requirements.txt / run.sh.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image

from .pdf_extractor import PageResult

# Default multi-language OCR model: English + Arabic + Urdu.
# Tesseract will recognize whichever of these scripts is actually present
# on the page; combining languages does not require knowing the document's
# language ahead of time.
DEFAULT_OCR_LANGUAGES = "eng+ara+urd"


def _available_languages() -> set:
    try:
        return set(pytesseract.get_languages(config=""))
    except Exception:
        return {"eng"}


def _resolve_lang_string(lang: str) -> str:
    """Fall back gracefully to whichever requested languages are actually installed."""
    available = _available_languages()
    requested = [l for l in lang.split("+") if l in available]
    if not requested:
        return "eng"
    return "+".join(requested)


@dataclass
class OCRExtractionResult:
    text: str
    pages: List[PageResult]
    num_pages: int
    engine_used: str = "tesseract-ocr"
    avg_confidence: float = 0.0
    ocr_languages: str = DEFAULT_OCR_LANGUAGES


def _ocr_image(image: Image.Image, lang: str) -> tuple[str, float]:
    config = "--oem 3 --psm 3"
    data = pytesseract.image_to_data(
        image, lang=lang, config=config, output_type=pytesseract.Output.DICT
    )
    words = []
    confidences = []
    for word, conf in zip(data["text"], data["conf"]):
        if word and word.strip():
            words.append(word)
            try:
                c = float(conf)
                if c >= 0:
                    confidences.append(c)
            except (ValueError, TypeError):
                pass
    text = " ".join(words)
    if not text.strip():
        text = pytesseract.image_to_string(image, lang=lang, config=config)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return text.strip(), avg_conf


def extract_scanned_pdf_text(file_bytes: bytes, dpi: int = 300, lang: str = DEFAULT_OCR_LANGUAGES) -> OCRExtractionResult:
    resolved_lang = _resolve_lang_string(lang)
    images = convert_from_bytes(file_bytes, dpi=dpi)
    pages = []
    confidences = []
    for i, img in enumerate(images, start=1):
        text, conf = _ocr_image(img, resolved_lang)
        pages.append(PageResult(page_number=i, text=text))
        confidences.append(conf)

    full_text = "\n\n".join(p.text for p in pages if p.text)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return OCRExtractionResult(
        text=full_text,
        pages=pages,
        num_pages=len(pages),
        avg_confidence=round(avg_confidence, 2),
        ocr_languages=resolved_lang,
    )


def extract_image_text(file_bytes: bytes, lang: str = DEFAULT_OCR_LANGUAGES) -> str:
    """OCR a single standalone image file (png/jpg/etc.)."""
    import io
    resolved_lang = _resolve_lang_string(lang)
    image = Image.open(io.BytesIO(file_bytes))
    text, _ = _ocr_image(image, resolved_lang)
    return text
