from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from ragkit.evals import (
    ABSTENTION_THRESHOLD,
    GROUNDEDNESS_THRESHOLD,
    MRR_THRESHOLD,
    NDCG_AT_K_THRESHOLD,
    RECALL_AT_K_THRESHOLD,
    format_markdown,
    load_qa,
    run_eval,
)


def test_run_eval_passes_gate():
    result = run_eval()
    assert result.passed
    assert result.recall_at_k >= RECALL_AT_K_THRESHOLD
    assert result.mrr >= MRR_THRESHOLD
    assert result.ndcg_at_k >= NDCG_AT_K_THRESHOLD
    assert result.mean_groundedness >= GROUNDEDNESS_THRESHOLD
    assert result.abstention_accuracy >= ABSTENTION_THRESHOLD


def test_run_eval_counts_match_labels():
    qa = load_qa()
    n_ans = sum(1 for i in qa["items"] if i["answerable"])
    n_unans = sum(1 for i in qa["items"] if not i["answerable"])
    result = run_eval()
    assert result.n_items == len(qa["items"])
    assert result.n_answerable == n_ans
    assert result.n_unanswerable == n_unans


def test_run_eval_perfect_abstention_negative_control():
    # Every unanswerable question must be abstained on, every answerable one answered.
    result = run_eval()
    assert result.unanswerable_abstained == result.n_unanswerable
    assert result.answerable_answered == result.n_answerable
    assert result.errors == []


def test_format_markdown_is_ascii_and_has_scores():
    md = format_markdown(run_eval())
    assert "MRR" in md and "nDCG" in md and "Abstention" in md
    md.encode("ascii")  # raises if any non-ASCII slipped into CLI/README output


def test_eval_to_dict_roundtrips_json():
    payload = run_eval().to_dict()
    assert json.loads(json.dumps(payload))["passed"] is True


def test_packaged_qa_matches_repo_qa():
    # The packaged copy (for pip-installed users) must not drift from the repo gold set.
    repo = Path(__file__).resolve().parents[1] / "evals" / "qa.json"
    packaged = resources.files("ragkit.data").joinpath("qa.json").read_text(encoding="utf-8")
    assert json.loads(repo.read_text(encoding="utf-8")) == json.loads(packaged)


def test_gold_chunk_ids_exist_in_corpus():
    # Every gold-relevant chunk id referenced by the QA set must be a real chunk.
    from ragkit.chunking import chunk_corpus
    from ragkit.pipeline import load_corpus

    real_ids = {c.chunk_id for c in chunk_corpus(load_corpus())}
    for item in load_qa()["items"]:
        for cid in item.get("relevant_chunk_ids", []):
            assert cid in real_ids, f"{item['qid']} references missing chunk {cid!r}"
