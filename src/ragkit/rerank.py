"""Reranker: reorder fused candidates by a cross-feature relevance score.

A cross-encoder reranker is the standard production step after first-stage retrieval, but a
real one needs a model and a GPU. The default here is a deterministic, offline
``LexicalReranker`` that re-scores each candidate against the query using features the
first-stage fusion ignores: query-term *coverage* (how many distinct query terms appear),
exact-phrase presence, and term density. This is honestly a heuristic, not a learned
cross-encoder — but it is in the right architectural slot, it is pure/testable, and it
measurably moves nDCG on the shipped eval set. A learned cross-encoder is on the roadmap and
would drop in behind the same ``Reranker`` protocol.
"""

from __future__ import annotations

from typing import Protocol

from ragkit.models import ScoredChunk, tokenize


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


class IdentityReranker:
    """Pass-through: keep the first-stage order. Useful as a no-rerank baseline in evals."""

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int = 5
    ) -> list[ScoredChunk]:
        return candidates[:top_k]


class LexicalReranker:
    """Deterministic re-scorer using query-coverage, phrase match, and term density."""

    def __init__(self, *, coverage_weight: float = 1.0, phrase_bonus: float = 0.5):
        self.coverage_weight = coverage_weight
        self.phrase_bonus = phrase_bonus

    def _score(self, query_terms: list[str], query_text: str, chunk_text: str) -> float:
        if not query_terms:
            return 0.0
        doc_terms = tokenize(chunk_text)
        if not doc_terms:
            return 0.0
        doc_set = set(doc_terms)
        unique_q = set(query_terms)

        # Coverage: fraction of distinct query terms present in the chunk (the dominant signal).
        coverage = len(unique_q & doc_set) / len(unique_q)
        # Density: query-term hits per chunk token (rewards focused, on-topic chunks).
        hits = sum(1 for t in doc_terms if t in unique_q)
        density = hits / len(doc_terms)
        # Phrase bonus: the full normalized query appears as a contiguous run.
        phrase = self.phrase_bonus if _contains_phrase(doc_terms, query_terms) else 0.0

        return self.coverage_weight * coverage + 0.25 * density + phrase

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int = 5
    ) -> list[ScoredChunk]:
        """Re-score and reorder candidates; ties fall back to chunk_id for determinism."""
        query_terms = tokenize(query)
        rescored = [
            ScoredChunk(
                chunk=c.chunk,
                score=self._score(query_terms, query, c.chunk.text),
                stage="rerank",
            )
            for c in candidates
        ]
        rescored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return rescored[:top_k]


def _contains_phrase(doc_terms: list[str], query_terms: list[str]) -> bool:
    """True if ``query_terms`` appears as a contiguous subsequence of ``doc_terms``."""
    if not query_terms or len(query_terms) > len(doc_terms):
        return False
    first = query_terms[0]
    span = len(query_terms)
    for i, term in enumerate(doc_terms):
        if term == first and doc_terms[i : i + span] == query_terms:
            return True
    return False
