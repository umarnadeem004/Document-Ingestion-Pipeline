"""
HTML web page text extraction module.

Strips scripts, styles, nav/footer boilerplate and extracts readable text
while preserving heading structure and paragraph breaks for downstream
recursive/semantic chunking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

from bs4 import BeautifulSoup, UnicodeDammit

NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "svg", "form"]
HEADING_TAGS: Set[str] = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Block-level tags whose text we want to capture. Nested blocks are skipped so
# <blockquote><p>…</p></blockquote> is not duplicated.
BLOCK_TAGS: Set[str] = HEADING_TAGS | {
    "p", "li", "td", "th", "blockquote", "pre", "div", "article", "section", "main",
}


@dataclass
class HTMLExtractionResult:
    text: str
    title: str
    headings: List[str]
    links_count: int


def _decode_html_bytes(file_bytes: bytes) -> str:
    """Detect encoding from bytes / meta tags before parsing."""
    dammit = UnicodeDammit(file_bytes, is_html=True)
    if dammit.unicode_markup:
        return dammit.unicode_markup
    raise ValueError(
        "Could not decode HTML content — unsupported or missing character encoding"
    )


def extract_html_text(file_bytes: bytes) -> HTMLExtractionResult:
    markup = _decode_html_bytes(file_bytes)
    soup = BeautifulSoup(markup, "lxml")

    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    for tag in soup(NOISE_TAGS):
        tag.decompose()

    headings: List[str] = []
    parts: List[str] = []

    body = soup.body or soup

    for element in body.find_all(BLOCK_TAGS):
        # Skip nested blocks — the outermost block already includes their text.
        if element.find_parent(BLOCK_TAGS) is not None:
            continue

        text = element.get_text(separator=" ", strip=True)
        if not text:
            continue

        name = element.name
        if name in HEADING_TAGS:
            headings.append(text)
            parts.append(f"\n## {text}\n")
        else:
            parts.append(text)

    # Fallback: if structural extraction produced nothing, grab all text
    if not parts:
        fallback = body.get_text(separator="\n", strip=True)
        if fallback:
            parts = [fallback]

    full_text = "\n\n".join(parts)
    links_count = len(soup.find_all("a"))

    return HTMLExtractionResult(
        text=full_text,
        title=title,
        headings=headings,
        links_count=links_count,
    )
