"""
Semantic Chunking Strategy.

Groups sentences into chunks based on semantic/topical similarity rather
than fixed size or pure structural boundaries. Sentences are embedded with
TF-IDF vectors (lightweight, no external model download required) and
consecutive-sentence cosine similarity is computed. A new chunk boundary is
introduced wherever similarity drops below an adaptive threshold (i.e. a
topic shift is detected), subject to min/max chunk size guardrails so
chunks stay usable for retrieval.
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .base import Chunk
from .recursive import _split_into_paragraphs, _split_into_sentences

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from preprocessing.stopwords import detect_script_stopwords


def _get_all_sentences(text: str) -> List[str]:
    sentences = []
    for para in _split_into_paragraphs(text):
        sentences.extend(_split_into_sentences(para))
    return [s.strip() for s in sentences if s.strip()]


def chunk_semantic(
    text: str,
    min_chunk_size_words: int = 60,
    max_chunk_size_words: int = 300,
    similarity_percentile: float = 30.0,
) -> List[Chunk]:
    """
    similarity_percentile: sentences whose similarity to the previous
    sentence falls below this percentile (of all consecutive similarities
    in the document) are treated as topic-shift boundaries.
    """
    if not text or not text.strip():
        return []

    sentences = _get_all_sentences(text)
    if len(sentences) <= 1:
        return _fallback_single_chunk(text)

    try:
        stop_words = detect_script_stopwords(text)
        vectorizer = TfidfVectorizer(stop_words=stop_words)
        vectors = vectorizer.fit_transform(sentences)
    except ValueError:
        # Empty vocabulary (e.g. all stopwords) - fall back to one chunk
        return _fallback_single_chunk(text)

    # Cosine similarity between each consecutive sentence pair
    sim_scores = []
    for i in range(len(sentences) - 1):
        sim = cosine_similarity(vectors[i], vectors[i + 1])[0][0]
        sim_scores.append(sim)

    if not sim_scores:
        return _fallback_single_chunk(text)

    threshold = float(np.percentile(sim_scores, similarity_percentile))

    chunks: List[Chunk] = []
    current_sentences = [sentences[0]]
    current_word_count = len(sentences[0].split())
    index = 0
    word_offset = 0

    def flush():
        nonlocal current_sentences, current_word_count, index, word_offset
        if not current_sentences:
            return
        chunk_text = " ".join(current_sentences)
        wc = len(chunk_text.split())
        chunks.append(Chunk(
            chunk_id=f"semantic-{index}",
            text=chunk_text,
            method="semantic",
            start_word=word_offset,
            end_word=word_offset + wc,
            word_count=wc,
            char_count=len(chunk_text),
            metadata={"sentence_count": len(current_sentences), "boundary_threshold": round(threshold, 4)},
        ))
        index += 1
        word_offset += wc
        current_sentences = []
        current_word_count = 0

    for i in range(1, len(sentences)):
        sent = sentences[i]
        sent_wc = len(sent.split())
        sim_to_prev = sim_scores[i - 1]

        is_topic_shift = sim_to_prev < threshold
        would_exceed_max = current_word_count + sent_wc > max_chunk_size_words
        meets_min = current_word_count >= min_chunk_size_words

        if (is_topic_shift and meets_min) or would_exceed_max:
            flush()

        current_sentences.append(sent)
        current_word_count += sent_wc

    flush()

    return chunks


def _fallback_single_chunk(text: str) -> List[Chunk]:
    wc = len(text.split())
    return [Chunk(
        chunk_id="semantic-0",
        text=text.strip(),
        method="semantic",
        start_word=0,
        end_word=wc,
        word_count=wc,
        char_count=len(text),
        metadata={"sentence_count": 1, "note": "fallback_single_chunk"},
    )]
