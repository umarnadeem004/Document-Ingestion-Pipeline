"""Lightweight Graph RAG: entity co-occurrence graph over chunks."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from .models import ChunkRecord
from .store import HybridRAGStore

# Unicode-aware tokens (Latin / Arabic / Urdu); length filter applied in extractor.
_ENTITY_RE = re.compile(r"[^\W_]{4,}", re.UNICODE)
_STOP = {
    "about", "after", "also", "been", "being", "both", "from", "have", "into",
    "more", "other", "such", "than", "that", "their", "there", "these", "this",
    "those", "through", "under", "very", "were", "what", "when", "where", "which",
    "while", "with", "would", "your",
}


class EntityGraph:
    """Co-occurrence graph linking entities that appear in the same chunk."""

    def __init__(self):
        self._entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
        self._chunk_to_entities: Dict[str, Set[str]] = {}
        self._entity_neighbors: Dict[str, Set[str]] = defaultdict(set)

    def build(self, chunks: List[ChunkRecord]) -> None:
        self._entity_to_chunks.clear()
        self._chunk_to_entities.clear()
        self._entity_neighbors.clear()

        for chunk in chunks:
            entities = self._extract_entities(chunk.text)
            self._chunk_to_entities[chunk.chunk_id] = entities
            for entity in entities:
                self._entity_to_chunks[entity].add(chunk.chunk_id)

        for chunk_id, entities in self._chunk_to_entities.items():
            entity_list = list(entities)
            for i, a in enumerate(entity_list):
                for b in entity_list[i + 1 :]:
                    self._entity_neighbors[a].add(b)
                    self._entity_neighbors[b].add(a)

    @staticmethod
    def _extract_entities(text: str, max_entities: int = 12) -> Set[str]:
        tokens = _ENTITY_RE.findall(text.lower())
        entities = []
        seen = set()
        for tok in tokens:
            if tok in _STOP or tok in seen:
                continue
            seen.add(tok)
            entities.append(tok)
            if len(entities) >= max_entities:
                break
        return set(entities)

    def query_entities(self, query: str) -> Set[str]:
        query_tokens = set(_ENTITY_RE.findall(query.lower()))
        matched = set()
        for token in query_tokens:
            if token in self._entity_to_chunks:
                matched.add(token)
        return matched

    def expand_chunk_ids(
        self,
        seed_chunk_ids: List[str],
        *,
        hops: int = 1,
        max_extra: int = 3,
    ) -> List[str]:
        """Return additional chunk_ids via entity neighborhood expansion."""
        extra: List[str] = []
        seen = set(seed_chunk_ids)

        frontier_entities: Set[str] = set()
        for chunk_id in seed_chunk_ids:
            frontier_entities.update(self._chunk_to_entities.get(chunk_id, set()))

        for _ in range(hops):
            next_entities: Set[str] = set()
            for entity in frontier_entities:
                for neighbor in self._entity_neighbors.get(entity, set()):
                    next_entities.add(neighbor)
            frontier_entities = next_entities
            for entity in frontier_entities:
                for chunk_id in self._entity_to_chunks.get(entity, set()):
                    if chunk_id not in seen:
                        extra.append(chunk_id)
                        seen.add(chunk_id)
                        if len(extra) >= max_extra:
                            return extra
        return extra


_graph: EntityGraph | None = None


def get_entity_graph(store: HybridRAGStore) -> EntityGraph:
    global _graph
    if _graph is None:
        _graph = EntityGraph()
    _graph.build(store.all_chunks())
    return _graph


def graph_expand(
    store: HybridRAGStore,
    query: str,
    seed_chunk_ids: List[str],
    *,
    enabled: bool = True,
    max_extra: int = 3,
) -> Tuple[List[str], List[str]]:
    """Return (expanded_chunk_ids, matched_entities)."""
    if not enabled or not seed_chunk_ids:
        return [], []

    graph = get_entity_graph(store)
    matched = graph.query_entities(query)
    extra = graph.expand_chunk_ids(seed_chunk_ids, max_extra=max_extra)
    return extra, sorted(matched)
