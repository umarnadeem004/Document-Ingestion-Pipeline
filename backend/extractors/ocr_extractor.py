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

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional

import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image

from .pdf_extractor import PageResult

# Repo-local user-space install (tools/ocr-env, created by run.sh on Linux).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BUNDLED_TESSERACT = os.path.join(_REPO_ROOT, "tools", "ocr-env", "bin", "tesseract")

# Common Windows installer location (often not on PATH for IDE/uvicorn processes).
_WINDOWS_TESSERACT_CANDIDATES = [
    os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Tesseract-OCR", "tesseract.exe"),
    os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Tesseract-OCR", "tesseract.exe"),
]


def _is_executable(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    if platform.system() == "Windows":
        return path.lower().endswith(".exe")
    return os.access(path, os.X_OK)


def _resolve_tesseract_cmd() -> Optional[str]:
    """Pick a Tesseract binary: PATH first, then OS-specific defaults."""
    for name in ("tesseract", "tesseract.exe"):
        found = shutil.which(name)
        if found:
            return found

    if platform.system() == "Windows":
        for candidate in _WINDOWS_TESSERACT_CANDIDATES:
            if _is_executable(candidate):
                return candidate
        return None

    if _is_executable(_BUNDLED_TESSERACT):
        return _BUNDLED_TESSERACT
    return None


def _configure_tesseract() -> None:
    cmd = _resolve_tesseract_cmd()
    if not cmd:
        return
    pytesseract.pytesseract.tesseract_cmd = cmd

    # Bundled Linux install ships its own tessdata; Windows installer uses its folder.
    if cmd == _BUNDLED_TESSERACT:
        tessdata = os.path.join(_REPO_ROOT, "tools", "ocr-env", "share", "tessdata")
        if os.path.isdir(tessdata):
            os.environ.setdefault("TESSDATA_PREFIX", tessdata)
    elif platform.system() == "Windows" and cmd.lower().endswith("tesseract.exe"):
        tessdata = os.path.join(os.path.dirname(cmd), "tessdata")
        if os.path.isdir(tessdata):
            os.environ.setdefault("TESSDATA_PREFIX", tessdata)


_configure_tesseract()

# Default multi-language OCR model: English + Arabic + Urdu.
DEFAULT_OCR_LANGUAGES = "eng+ara+urd"

_TESSERACT_MISSING_MSG = (
    "Tesseract OCR is not installed or not on PATH. "
    "On Windows: install from https://github.com/UB-Mannheim/tesseract/wiki "
    "(default: C:\\Program Files\\Tesseract-OCR\\tesseract.exe). "
    "On Linux: sudo apt-get install -y tesseract-ocr poppler-utils "
    "tesseract-ocr-ara tesseract-ocr-urd — or run ./run.sh."
)


def _ensure_tesseract_available() -> None:
    cmd = _resolve_tesseract_cmd()
    if not cmd:
        raise RuntimeError(_TESSERACT_MISSING_MSG)
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        subprocess.run(
            [cmd, "--version"],
            capture_output=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(
            f"Tesseract was found at {cmd} but could not be executed: {e}"
        ) from e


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


def extract_scanned_pdf_text(
    file_bytes: bytes, dpi: int = 300, lang: str = DEFAULT_OCR_LANGUAGES
) -> OCRExtractionResult:
    _ensure_tesseract_available()
    resolved_lang = _resolve_lang_string(lang)
    images = convert_from_bytes(file_bytes, dpi=dpi)
    if not images:
        raise ValueError("PDF produced no page images for OCR")

    pages = []
    confidences = []
    for i, img in enumerate(images, start=1):
        text, conf = _ocr_image(img, resolved_lang)
        pages.append(PageResult(page_number=i, text=text))
        confidences.append(conf)

    full_text = "\n\n".join(p.text for p in pages if p.text)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    if not full_text.strip():
        raise ValueError(
            "OCR completed but extracted no readable text. "
            f"Languages used: {resolved_lang}. "
            "Check that the required tessdata packs are installed."
        )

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

    _ensure_tesseract_available()
    resolved_lang = _resolve_lang_string(lang)
    image = Image.open(io.BytesIO(file_bytes))
    text, _ = _ocr_image(image, resolved_lang)
    if not text.strip():
        raise ValueError(
            "OCR completed but extracted no readable text from image. "
            f"Languages used: {resolved_lang}."
        )
    return text
