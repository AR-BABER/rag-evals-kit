"""Retrieval & answer metrics — the defensible core.

Every metric is a pure function with no I/O, randomness, or wall-clock, so results are
bit-stable and each has a hand-computed golden test (see ``tests/test_metrics.py``).

Retrieval metrics take a ranked list of retrieved ids and a set of gold-relevant ids:

* ``recall_at_k`` — fraction of gold ids found in the top k.
* ``reciprocal_rank`` / MRR — 1 / rank of the first relevant id.
* ``ndcg_at_k`` — rank-discounted gain with binary relevance, normalized by the ideal DCG.

Answer metrics operate on a generated ``Answer`` vs. the labeled question:

* groundedness (re-exported from ``generate``) — answer support by cited context.
* abstention correctness — did the system say "I don't know" exactly on the questions that
  are labeled unanswerable (the negative control)?

Definitions are documented in SPECS.md §4.
"""

from __future__ import annotations

import math

from ragkit.generate import groundedness

__all__ = [
    "average_precision",
    "dcg",
    "groundedness",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of gold-relevant ids present in the top ``k`` retrieved ids."""
    if not relevant_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    hits = len(top & relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top ``k`` retrieved ids that are gold-relevant."""
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(top)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / (1-based rank of the first relevant id); 0.0 if none of them is retrieved."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rankings: list[list[str]], relevants: list[set[str]]) -> float:
    """Mean of ``reciprocal_rank`` over many (ranking, relevant-set) pairs."""
    if not rankings:
        return 0.0
    total = sum(reciprocal_rank(r, rel) for r, rel in zip(rankings, relevants, strict=True))
    return total / len(rankings)


def dcg(relevances: list[int]) -> float:
    """Discounted cumulative gain with the standard log2(rank+1) discount (binary or graded)."""
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized DCG@k with binary relevance (1 if id is gold-relevant, else 0).

    DCG of the actual top-k ranking divided by the ideal DCG (all relevant items ranked
    first). Returns 0.0 when there are no relevant items.
    """
    if not relevant_ids:
        return 0.0
    gains = [1 if cid in relevant_ids else 0 for cid in retrieved_ids[:k]]
    actual = dcg(gains)
    ideal_hits = min(len(relevant_ids), k)
    ideal = dcg([1] * ideal_hits)
    return actual / ideal if ideal > 0 else 0.0


def average_precision(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Average precision: mean of precision@rank at each rank where a relevant id is hit."""
    if not relevant_ids:
        return 0.0
    hits = 0
    score = 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            hits += 1
            score += hits / rank
    return score / len(relevant_ids)
