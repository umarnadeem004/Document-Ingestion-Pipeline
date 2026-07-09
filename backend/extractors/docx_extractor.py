"""
DOCX (Microsoft Word) text extraction module.

Extracts paragraph text and table content, preserving paragraph order and
basic structural cues (e.g. headings) which downstream recursive chunking
relies on for context-aware splitting.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List

import docx


@dataclass
class DocxExtractionResult:
    text: str
    num_paragraphs: int
    num_tables: int
    headings: List[str]


def _append_paragraph(para, parts: List[str], headings: List[str]) -> None:
    text = para.text.strip()
    if not text:
        return
    style_name = (para.style.name or "").lower() if para.style else ""
    if "heading" in style_name or "title" in style_name:
        headings.append(text)
        parts.append(f"\n## {text}\n")
    else:
        parts.append(text)


def extract_docx_text(file_bytes: bytes) -> DocxExtractionResult:
    document = docx.Document(io.BytesIO(file_bytes))

    parts: List[str] = []
    headings: List[str] = []

    for para in document.paragraphs:
        _append_paragraph(para, parts, headings)

    # Headers and footers often hold title/page metadata omitted from body paragraphs.
    for section in document.sections:
        for container in (section.header, section.footer):
            if container is None:
                continue
            for para in container.paragraphs:
                _append_paragraph(para, parts, headings)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                parts.append(row_text)

    full_text = "\n\n".join(parts)

    return DocxExtractionResult(
        text=full_text,
        num_paragraphs=len(document.paragraphs),
        num_tables=len(document.tables),
        headings=headings,
    )
