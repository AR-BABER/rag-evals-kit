from __future__ import annotations

import math

from ragkit import metrics

# A fixed ranked list and gold set used across several golden cases.
RANKED = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "d"}  # relevant items at ranks 2 and 4


def test_recall_at_k_full_and_partial():
    assert metrics.recall_at_k(RANKED, RELEVANT, 5) == 1.0  # both found in top 5
    assert metrics.recall_at_k(RANKED, RELEVANT, 2) == 0.5  # only 'b' in top 2
    assert metrics.recall_at_k(RANKED, RELEVANT, 1) == 0.0  # 'a' not relevant


def test_recall_empty_relevant_is_zero():
    assert metrics.recall_at_k(RANKED, set(), 5) == 0.0


def test_precision_at_k():
    # top 4 = a,b,c,d -> 2 relevant of 4 -> 0.5
    assert metrics.precision_at_k(RANKED, RELEVANT, 4) == 0.5
    assert metrics.precision_at_k(RANKED, RELEVANT, 0) == 0.0
    assert metrics.precision_at_k([], RELEVANT, 3) == 0.0


def test_reciprocal_rank_first_relevant_at_2():
    assert metrics.reciprocal_rank(RANKED, RELEVANT) == 0.5  # first relevant is 'b' at rank 2


def test_reciprocal_rank_none_found():
    assert metrics.reciprocal_rank(["x", "y"], RELEVANT) == 0.0


def test_mean_reciprocal_rank():
    # rr=1.0 (relevant at rank 1) and rr=0.5 (relevant at rank 2) -> mean 0.75
    rankings = [["b", "a"], ["a", "d"]]
    relevants = [{"b"}, {"d"}]
    assert metrics.mean_reciprocal_rank(rankings, relevants) == 0.75


def test_mean_reciprocal_rank_empty():
    assert metrics.mean_reciprocal_rank([], []) == 0.0


def test_dcg_hand_computed():
    # gains [1, 0, 1] -> 1/log2(2) + 0 + 1/log2(4) = 1.0 + 0 + 0.5 = 1.5
    assert math.isclose(metrics.dcg([1, 0, 1]), 1.5, rel_tol=1e-9)


def test_ndcg_at_k_hand_computed():
    # ranked a,b,c,d,e ; relevant {b,d} -> gains at k=5: [0,1,0,1,0]
    # DCG = 1/log2(3) + 1/log2(5) = 0.63093 + 0.43068 = 1.06160
    # ideal: two relevant first -> 1/log2(2) + 1/log2(3) = 1 + 0.63093 = 1.63093
    # nDCG = 1.06160 / 1.63093 = 0.65091
    val = metrics.ndcg_at_k(RANKED, RELEVANT, 5)
    assert math.isclose(val, 0.65091, abs_tol=1e-4)


def test_ndcg_perfect_ranking_is_one():
    assert metrics.ndcg_at_k(["b", "d", "a"], {"b", "d"}, 3) == 1.0


def test_ndcg_empty_relevant_is_zero():
    assert metrics.ndcg_at_k(RANKED, set(), 5) == 0.0


def test_average_precision_hand_computed():
    # relevant at ranks 2 and 4: precision (1/2) at first hit, (2/4) at second -> mean 0.5
    assert math.isclose(metrics.average_precision(RANKED, RELEVANT), 0.5, rel_tol=1e-9)


def test_average_precision_empty():
    assert metrics.average_precision(RANKED, set()) == 0.0
