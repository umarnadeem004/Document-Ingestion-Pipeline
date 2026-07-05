"""
HTML web page text extraction module.

Strips scripts, styles, nav/footer boilerplate and extracts readable text
while preserving heading structure and paragraph breaks for downstream
recursive/semantic chunking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from bs4 import BeautifulSoup

NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "svg", "form"]


@dataclass
class HTMLExtractionResult:
    text: str
    title: str
    headings: List[str]
    links_count: int


def extract_html_text(file_bytes: bytes) -> HTMLExtractionResult:
    soup = BeautifulSoup(file_bytes, "lxml")

    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    for tag in soup(NOISE_TAGS):
        tag.decompose()

    headings: List[str] = []
    parts: List[str] = []

    body = soup.body or soup

    for element in body.descendants:
        name = getattr(element, "name", None)
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = element.get_text(strip=True)
            if text:
                headings.append(text)
                parts.append(f"\n## {text}\n")
        elif name in ("p", "li", "td", "blockquote"):
            text = element.get_text(strip=True)
            if text:
                parts.append(text)

    # Fallback: if structural extraction produced nothing, grab all text
    if not parts:
        parts = [body.get_text(separator="\n", strip=True)]

    full_text = "\n\n".join(parts)
    links_count = len(soup.find_all("a"))

    return HTMLExtractionResult(
        text=full_text,
        title=title,
        headings=headings,
        links_count=links_count,
    )
