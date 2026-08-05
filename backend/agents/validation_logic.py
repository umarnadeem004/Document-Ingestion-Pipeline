"""Answer-support validation shared by the LangGraph validation node and both
framework demos, so hallucination-checking logic exists in exactly one place.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "and", "or", "in", "on", "for", "with", "as", "by", "at", "this", "that", "it",
    "its", "from", "you", "your", "i", "we", "they", "he", "she", "not", "can", "will",
}
_REFUSAL_MARKERS = (
    "i don't have context",
    "no relevant documents found",
    "rag index is empty",
)


@dataclass
class ValidationResult:
    score: float
    passed: bool
    feedback: str
    unsupported_claims: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "passed": self.passed,
            "feedback": self.feedback,
            "unsupported_claims": self.unsupported_claims,
        }


def is_refusal(answer: str) -> bool:
    """True for the canonical 'no context' refusal text (and similar), which makes
    no factual claims and therefore needs no citations or support-checking."""
    lower = (answer or "").lower()
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def _heuristic_score(answer: str, contexts: List[Any]) -> Tuple[float, List[str]]:
    if not answer or not answer.strip():
        return 0.0, ["Empty answer."]

    if is_refusal(answer):
        return 1.0, []  # a refusal makes no claims, so it can't be unsupported

    if not contexts:
        return 0.0, ["Answer given but no contexts were retrieved to support it."]

    context_terms = set()
    for c in contexts:
        context_terms |= set(_WORD.findall(c.chunk.text.lower()))

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(answer) if s.strip()]
    if not sentences:
        return 0.0, ["Answer could not be split into sentences."]

    unsupported: List[str] = []
    supported_count = 0
    for sentence in sentences:
        terms = set(_WORD.findall(sentence.lower())) - _STOPWORDS
        if not terms:
            supported_count += 1
            continue
        overlap = len(terms & context_terms) / len(terms)
        if overlap >= 0.3:
            supported_count += 1
        else:
            unsupported.append(sentence)

    return supported_count / len(sentences), unsupported


def _extract_json(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None


def _llm_judge(query: str, answer: str, contexts: List[Any]) -> Optional[Tuple[float, List[str]]]:
    from rag.llm_client import get_llm_client

    client, model, _provider = get_llm_client()
    if client is None:
        return None

    context_block = "\n\n".join(
        f"[{i}] {c.chunk.text[:600]}" for i, c in enumerate(contexts, start=1)
    ) or "(no context retrieved)"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict fact-checking judge. Given a document context and an "
                        "answer, decide whether every claim in the answer is directly supported "
                        "by the context. Respond with ONLY compact JSON, no markdown fences: "
                        '{"score": <0.0-1.0>, "unsupported_claims": ["..."]}'
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nContext:\n{context_block}\n\nAnswer:\n{answer}",
                },
            ],
            temperature=0.0,
            max_tokens=300,
        )
        data = _extract_json((response.choices[0].message.content or "").strip())
        if not data:
            return None
        score = float(data.get("score", 0.0))
        unsupported = [str(c) for c in data.get("unsupported_claims", []) if c]
        return max(0.0, min(1.0, score)), unsupported
    except Exception:
        return None


def score_answer_support(
    query: str,
    answer: str,
    contexts: List[Any],
    *,
    use_llm: bool = True,
    pass_threshold: float = 0.5,
) -> ValidationResult:
    """Check whether `answer` is actually supported by the retrieved `contexts`.

    Tries an LLM-as-judge pass first (more accurate, catches subtle unsupported
    claims); falls back to a keyword-overlap heuristic when no LLM key is set or
    the judge call fails, so validation always produces a usable signal.
    """
    if use_llm:
        judged = _llm_judge(query, answer, contexts)
        if judged is not None:
            score, unsupported = judged
            passed = score >= pass_threshold
            return ValidationResult(
                score=score,
                passed=passed,
                feedback=f"LLM-judged: {'supported' if passed else 'insufficiently supported'}",
                unsupported_claims=unsupported,
            )

    score, unsupported = _heuristic_score(answer, contexts)
    passed = score >= pass_threshold
    return ValidationResult(
        score=score,
        passed=passed,
        feedback=f"Heuristic overlap check: {'supported' if passed else 'insufficiently supported'}",
        unsupported_claims=unsupported,
    )
