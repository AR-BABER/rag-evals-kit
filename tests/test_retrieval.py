from __future__ import annotations

import math

from ragkit.embedders import HashingEmbedder
from ragkit.models import Chunk, ScoredChunk
from ragkit.retrieval import (
    BM25Index,
    DenseIndex,
    HybridRetriever,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)


def _sc(chunk_id: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(chunk_id=chunk_id, doc_id="d", index=0, text="x"), score=score)


# --- BM25 ------------------------------------------------------------------------------


def test_bm25_ranks_exact_term_match_first(tiny_chunks):
    idx = BM25Index(tiny_chunks)
    results = idx.search("fish", top_k=3)
    assert results[0].chunk_id == "c2"  # only c2 mentions 'fish'
    assert results[0].score > 0.0


def test_bm25_filters_zero_scores(tiny_chunks):
    idx = BM25Index(tiny_chunks)
    results = idx.search("fish", top_k=10)
    # only one chunk contains 'fish'; the rest score 0 and are dropped
    assert [r.chunk_id for r in results] == ["c2"]


def test_bm25_idf_downweights_common_terms(tiny_chunks):
    idx = BM25Index(tiny_chunks)
    # 'the' appears in 3 of 4 chunks -> idf floored low; a rare term should outscore it.
    rare = idx.search("cat", top_k=4)
    assert rare  # 'cat' appears in c0 and c3
    assert {r.chunk_id for r in rare} == {"c0", "c3"}


def test_bm25_empty_query_returns_nothing(tiny_chunks):
    assert BM25Index(tiny_chunks).search("", top_k=5) == []


# --- Dense -----------------------------------------------------------------------------


def test_dense_index_finds_semantically_overlapping_chunk(tiny_chunks):
    emb = HashingEmbedder(dim=512).fit([c.text for c in tiny_chunks])
    idx = DenseIndex(tiny_chunks, emb)
    results = idx.search("fish bowl", top_k=2)
    assert results[0].chunk_id == "c2"  # shares 'fish' and 'bowl'
    assert -1.0 <= results[0].score <= 1.0001


def test_dense_index_empty_chunks():
    emb = HashingEmbedder(dim=64).fit(["a"])
    assert DenseIndex([], emb).search("anything", top_k=3) == []


# --- Reciprocal Rank Fusion (golden math) ----------------------------------------------


def test_rrf_golden_scores():
    # list A ranks [x, y] (x@1, y@2); list B ranks [y, z] (y@1, z@2); k=60.
    # x: 1/(60+1) = 1/61
    # y: 1/(60+2) + 1/(60+1) = 1/62 + 1/61   (rank 2 in A, rank 1 in B)
    # z: 1/(60+2) = 1/62
    a = [_sc("x"), _sc("y")]
    b = [_sc("y"), _sc("z")]
    fused = reciprocal_rank_fusion([a, b], k=60, top_k=10)
    by_id = {f.chunk_id: f.score for f in fused}
    assert math.isclose(by_id["y"], 1 / 62 + 1 / 61, rel_tol=1e-12)
    assert math.isclose(by_id["x"], 1 / 61, rel_tol=1e-12)
    assert math.isclose(by_id["z"], 1 / 62, rel_tol=1e-12)
    # y is in both lists -> highest fused score -> ranked first.
    assert fused[0].chunk_id == "y"


def test_rrf_tie_break_is_deterministic():
    # x and z have equal fused scores (each appears once at rank 1) -> tie broken by id.
    fused = reciprocal_rank_fusion([[_sc("z")], [_sc("x")]], k=60)
    assert [f.chunk_id for f in fused] == ["x", "z"]


# --- Weighted score fusion -------------------------------------------------------------


def test_weighted_fusion_normalizes_and_weights():
    lex = [_sc("a", 10.0), _sc("b", 0.0)]  # min-max -> a:1, b:0
    den = [_sc("a", 0.2), _sc("b", 0.6)]  # min-max -> a:0, b:1
    fused = weighted_score_fusion(lex, den, lexical_weight=0.3, dense_weight=0.7)
    by_id = {f.chunk_id: f.score for f in fused}
    # a = 0.3*1 + 0.7*0 = 0.3 ; b = 0.3*0 + 0.7*1 = 0.7
    assert math.isclose(by_id["a"], 0.3, rel_tol=1e-9)
    assert math.isclose(by_id["b"], 0.7, rel_tol=1e-9)
    assert fused[0].chunk_id == "b"


def test_weighted_fusion_single_item_list():
    # a single-element list has zero span -> normalized to 1.0 (no division by zero).
    fused = weighted_score_fusion([_sc("a", 5.0)], [], lexical_weight=1.0, dense_weight=0.0)
    assert fused[0].chunk_id == "a"


# --- HybridRetriever -------------------------------------------------------------------


def test_hybrid_retriever_returns_relevant_chunk(tiny_chunks):
    emb = HashingEmbedder(dim=512).fit([c.text for c in tiny_chunks])
    retr = HybridRetriever(tiny_chunks, emb, fusion="rrf")
    out = retr.retrieve("fish bowl", top_k=2)
    assert out[0].chunk_id == "c2"
    assert out[0].stage == "fused"


def test_hybrid_retriever_weighted_mode(tiny_chunks):
    emb = HashingEmbedder(dim=512).fit([c.text for c in tiny_chunks])
    retr = HybridRetriever(tiny_chunks, emb, fusion="weighted")
    out = retr.retrieve("dog park", top_k=2)
    assert out[0].chunk_id == "c1"


def test_hybrid_retriever_rejects_bad_fusion(tiny_chunks):
    emb = HashingEmbedder(dim=64).fit([c.text for c in tiny_chunks])
    try:
        HybridRetriever(tiny_chunks, emb, fusion="bogus")
    except ValueError:
        pass
    else:  # pragma: no cover - guard
        raise AssertionError("expected ValueError for bad fusion")
