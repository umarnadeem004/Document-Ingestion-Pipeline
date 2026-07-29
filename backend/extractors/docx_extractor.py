"""
DOCX (Microsoft Word) text extraction module.

Extracts paragraph text and table content in document body order so mid-document
tables are not appended after all paragraphs. Recursive chunking relies on this
order for context-aware splitting.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Iterator, List, Union

import docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


@dataclass
class DocxExtractionResult:
    text: str
    num_paragraphs: int
    num_tables: int
    headings: List[str]


def _append_paragraph(para: Paragraph, parts: List[str], headings: List[str]) -> None:
    text = para.text.strip()
    if not text:
        return
    style_name = (para.style.name or "").lower() if para.style else ""
    if "heading" in style_name or "title" in style_name:
        headings.append(text)
        parts.append(f"\n## {text}\n")
    else:
        parts.append(text)


def _append_table(table: Table, parts: List[str]) -> None:
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        row_text = " | ".join(c for c in cells if c)
        if row_text:
            parts.append(row_text)


def _iter_block_items(document: DocxDocument) -> Iterator[Union[Paragraph, Table]]:
    """Yield paragraphs and tables in the order they appear in the document body."""
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def extract_docx_text(file_bytes: bytes) -> DocxExtractionResult:
    document = docx.Document(io.BytesIO(file_bytes))

    parts: List[str] = []
    headings: List[str] = []
    num_tables = 0

    for block in _iter_block_items(document):
        if isinstance(block, Paragraph):
            _append_paragraph(block, parts, headings)
        else:
            num_tables += 1
            _append_table(block, parts)

    # Headers and footers often hold title/page metadata omitted from body paragraphs.
    for section in document.sections:
        for container in (section.header, section.footer):
            if container is None:
                continue
            for para in container.paragraphs:
                _append_paragraph(para, parts, headings)

    full_text = "\n\n".join(parts)

    return DocxExtractionResult(
        text=full_text,
        num_paragraphs=len(document.paragraphs),
        num_tables=num_tables or len(document.tables),
        headings=headings,
    )
