"""Hybrid retrieval: lexical BM25 + dense cosine, fused with Reciprocal Rank Fusion.

Three pure, independently-testable pieces:

* ``BM25Index`` — a small, correct Okapi BM25 over the chunk tokens (no external dep).
* ``DenseIndex`` — in-memory cosine similarity over embedder vectors (numpy).
* ``reciprocal_rank_fusion`` — combines two ranked lists by rank, not by raw score, so the
  two scorers' incomparable score scales never need calibrating.

``HybridRetriever`` wires them together. BM25 statistics and the RRF math are bit-stable, so
each has a hand-computed golden test (see ``tests/test_retrieval.py``). The 0.7/0.3-style
weighted-merge idea this generalizes came from production OER hybrid search; here the default
fusion is rank-based (RRF), with a weighted-score fuser available as an alternative.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ragkit.embedders.base import Embedder
from ragkit.models import Chunk, ScoredChunk, tokenize

# Okapi BM25 free parameters (standard defaults).
BM25_K1 = 1.5
BM25_B = 0.75
# RRF damping constant (Cormack et al. 2009 use 60).
RRF_K = 60


class BM25Index:
    """Okapi BM25 lexical index over a list of chunks. Deterministic; no I/O."""

    def __init__(self, chunks: list[Chunk], *, k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.chunks = chunks
        self._doc_tokens: list[list[str]] = [tokenize(c.text) for c in chunks]
        self._doc_len = [len(t) for t in self._doc_tokens]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        self._tf: list[Counter[str]] = [Counter(t) for t in self._doc_tokens]
        n = len(chunks)
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                df[term] += 1
        # BM25 idf with the +0.5 smoothing; floored at 0 so a term in every doc can't go negative.
        self._idf: dict[str, float] = {
            term: max(0.0, math.log((n - freq + 0.5) / (freq + 0.5) + 1.0))
            for term, freq in df.items()
        }

    def _score_doc(self, query_terms: list[str], doc_idx: int) -> float:
        if self._avgdl == 0.0:
            return 0.0
        tf = self._tf[doc_idx]
        dl = self._doc_len[doc_idx]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            score += idf * (freq * (self.k1 + 1)) / denom
        return score

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks by BM25 score (descending; ties broken by chunk order)."""
        query_terms = tokenize(query)
        scored = [
            ScoredChunk(chunk=chunk, score=self._score_doc(query_terms, i), stage="bm25")
            for i, chunk in enumerate(self.chunks)
        ]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:top_k]


class DenseIndex:
    """In-memory dense vector index using cosine similarity (vectors are L2-normalized)."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self._matrix = embedder.embed([c.text for c in chunks])  # (n, dim), normalized

    def search(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks by cosine similarity to the query."""
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]  # (dim,), normalized
        sims = self._matrix @ q  # cosine, since both sides are unit-norm
        order = np.argsort(-sims, kind="stable")[:top_k]
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(sims[i]), stage="dense") for i in order
        ]


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], *, k: int = RRF_K, top_k: int = 10
) -> list[ScoredChunk]:
    """Fuse several ranked lists by Reciprocal Rank Fusion: score = sum 1 / (k + rank).

    Rank is 1-based within each input list. RRF combines lists by *position*, so the two
    retrievers' incomparable score scales (BM25 magnitudes vs. cosine in [-1, 1]) never need
    to be calibrated. Ties are broken by chunk_id for determinism.
    """
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, scored in enumerate(ranking, start=1):
            cid = scored.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            by_id[cid] = scored.chunk
    items = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ScoredChunk(chunk=by_id[cid], score=score, stage="fused") for cid, score in items][
        :top_k
    ]


def weighted_score_fusion(
    lexical: list[ScoredChunk],
    dense: list[ScoredChunk],
    *,
    lexical_weight: float = 0.3,
    dense_weight: float = 0.7,
    top_k: int = 10,
) -> list[ScoredChunk]:
    """Alternative fuser: min-max normalize each list's scores, then weighted-sum them.

    Mirrors the 0.3 lexical / 0.7 dense weighted merge used in the production OER retriever.
    Min-max normalization puts both scorers on [0, 1] before combining.
    """

    def _normalized(items: list[ScoredChunk]) -> dict[str, float]:
        if not items:
            return {}
        scores = [s.score for s in items]
        lo, hi = min(scores), max(scores)
        span = hi - lo
        return {s.chunk_id: (1.0 if span == 0 else (s.score - lo) / span) for s in items}

    lex_norm = _normalized(lexical)
    dense_norm = _normalized(dense)
    by_id: dict[str, Chunk] = {s.chunk_id: s.chunk for s in (*lexical, *dense)}
    fused = {
        cid: lexical_weight * lex_norm.get(cid, 0.0) + dense_weight * dense_norm.get(cid, 0.0)
        for cid in by_id
    }
    items = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ScoredChunk(chunk=by_id[cid], score=score, stage="fused") for cid, score in items][
        :top_k
    ]


class HybridRetriever:
    """Lexical BM25 + dense cosine, fused (RRF by default, weighted-score optional)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        fusion: str = "rrf",
        candidate_k: int = 20,
    ):
        if fusion not in {"rrf", "weighted"}:
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        self.chunks = chunks
        self.fusion = fusion
        self.candidate_k = candidate_k
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embedder)

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Retrieve ``top_k`` chunks by fusing the lexical and dense candidate lists."""
        lex = self.bm25.search(query, top_k=self.candidate_k)
        den = self.dense.search(query, top_k=self.candidate_k)
        if self.fusion == "weighted":
            return weighted_score_fusion(lex, den, top_k=top_k)
        return reciprocal_rank_fusion([lex, den], top_k=top_k)
