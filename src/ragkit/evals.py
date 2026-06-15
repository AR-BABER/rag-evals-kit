"""Eval harness: grade the whole RAG pipeline against a labeled QA set.

This is the centerpiece. Over a SYNTHETIC labeled QA set (``evals/qa.json``) it measures the
two things that actually matter for a RAG system, and gates CI on both:

* **Retrieval quality** (answerable questions only): recall@k, MRR, nDCG@k against the gold
  relevant chunk ids.
* **Answer behaviour**: mean groundedness of produced answers, and — the negative-control —
  **abstention correctness**: does the system say "I don't know" exactly on the questions
  that are labeled unanswerable, and answer the ones that are answerable?

``run_eval`` returns an ``EvalResult``; ``EvalResult.passed`` enforces the SPECS §8 gate. The
CLI's ``ragkit eval`` exits non-zero on failure, so CI blocks any regression. Thresholds are
floors set *below* the measured values with margin (see SPECS §4) — never the other way round.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from ragkit.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from ragkit.models import Document
from ragkit.pipeline import RagPipeline, load_corpus

# CI gate thresholds. Floors set below the measured values with margin (SPECS §4/§8).
RECALL_AT_K_THRESHOLD = 0.80
MRR_THRESHOLD = 0.80
NDCG_AT_K_THRESHOLD = 0.80
GROUNDEDNESS_THRESHOLD = 0.90
ABSTENTION_THRESHOLD = 1.00  # the negative control must be perfect on the curated set

DEFAULT_K = 5


@dataclass
class EvalResult:
    n_items: int
    n_answerable: int
    n_unanswerable: int
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    mean_groundedness: float
    abstention_accuracy: float
    answerable_answered: int
    unanswerable_abstained: int
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.recall_at_k >= RECALL_AT_K_THRESHOLD
            and self.mrr >= MRR_THRESHOLD
            and self.ndcg_at_k >= NDCG_AT_K_THRESHOLD
            and self.mean_groundedness >= GROUNDEDNESS_THRESHOLD
            and self.abstention_accuracy >= ABSTENTION_THRESHOLD
        )

    def to_dict(self) -> dict:
        return {
            "n_items": self.n_items,
            "n_answerable": self.n_answerable,
            "n_unanswerable": self.n_unanswerable,
            "k": self.k,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "mean_groundedness": round(self.mean_groundedness, 4),
            "abstention_accuracy": round(self.abstention_accuracy, 4),
            "thresholds": {
                "recall_at_k": RECALL_AT_K_THRESHOLD,
                "mrr": MRR_THRESHOLD,
                "ndcg_at_k": NDCG_AT_K_THRESHOLD,
                "mean_groundedness": GROUNDEDNESS_THRESHOLD,
                "abstention_accuracy": ABSTENTION_THRESHOLD,
            },
            "passed": self.passed,
        }


def load_qa(path: str | Path | None = None) -> dict:
    """Load the labeled QA set (defaults to the repo's ``evals/qa.json``)."""
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "evals" / "qa.json"
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    # Fallback for installed wheels: the packaged copy next to the corpus.
    res = resources.files("ragkit.data").joinpath("qa.json")
    if res.is_file():
        return json.loads(res.read_text(encoding="utf-8"))
    raise FileNotFoundError("could not locate evals/qa.json")


def run_eval(
    *,
    documents: list[Document] | None = None,
    qa: dict | None = None,
    pipeline: RagPipeline | None = None,
    k: int = DEFAULT_K,
) -> EvalResult:
    """Run the full pipeline over the QA set and score retrieval, grounding, and abstention."""
    documents = documents if documents is not None else load_corpus()
    qa = qa or load_qa()
    pipeline = pipeline or RagPipeline.from_corpus(documents)
    items = qa["items"]

    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    groundedness_scores: list[float] = []
    answerable_answered = 0
    unanswerable_abstained = 0
    n_answerable = 0
    n_unanswerable = 0
    errors: list[str] = []

    for item in items:
        question = item["question"]
        answerable = bool(item["answerable"])
        gold = set(item.get("relevant_chunk_ids", []))
        result = pipeline.query(question, retrieve_k=10, top_k=k)
        retrieved_ids = [s.chunk_id for s in result.retrieved]

        if answerable:
            n_answerable += 1
            recalls.append(recall_at_k(retrieved_ids, gold, k))
            rrs.append(reciprocal_rank(retrieved_ids, gold))
            ndcgs.append(ndcg_at_k(retrieved_ids, gold, k))
            if not result.answer.abstained:
                answerable_answered += 1
                groundedness_scores.append(result.answer.support_score)
            else:
                errors.append(f"abstained on answerable {item['qid']!r}")
        else:
            n_unanswerable += 1
            if result.answer.abstained:
                unanswerable_abstained += 1
            else:
                errors.append(f"answered unanswerable {item['qid']!r}")

    correct_abstention = answerable_answered + unanswerable_abstained
    abstention_accuracy = correct_abstention / len(items) if items else 0.0

    return EvalResult(
        n_items=len(items),
        n_answerable=n_answerable,
        n_unanswerable=n_unanswerable,
        k=k,
        recall_at_k=_mean(recalls),
        mrr=_mean(rrs),
        ndcg_at_k=_mean(ndcgs),
        mean_groundedness=_mean(groundedness_scores),
        abstention_accuracy=abstention_accuracy,
        answerable_answered=answerable_answered,
        unanswerable_abstained=unanswerable_abstained,
        errors=errors,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def format_markdown(result: EvalResult) -> str:
    """Render the scorecard as a Markdown table (used to keep the README in sync)."""
    r = result
    status = "PASS" if r.passed else "FAIL"
    lines = [
        "<!-- generated by `ragkit eval --markdown`; do not edit by hand -->",
        f"**RAG eval - {status}** "
        f"(gate: recall@{r.k} >= {RECALL_AT_K_THRESHOLD}, MRR >= {MRR_THRESHOLD}, "
        f"nDCG@{r.k} >= {NDCG_AT_K_THRESHOLD}, groundedness >= {GROUNDEDNESS_THRESHOLD}, "
        f"abstention == {ABSTENTION_THRESHOLD})",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Questions ({r.n_answerable} answerable, {r.n_unanswerable} unanswerable) "
        f"| {r.n_items} |",
        f"| Recall@{r.k} (answerable) | {r.recall_at_k:.3f} |",
        f"| **MRR** | **{r.mrr:.3f}** |",
        f"| **nDCG@{r.k}** | **{r.ndcg_at_k:.3f}** |",
        f"| Mean groundedness (answered) | {r.mean_groundedness:.3f} |",
        f"| **Abstention correctness** | **{r.abstention_accuracy:.3f}** |",
        f"| - answerable answered | {r.answerable_answered}/{r.n_answerable} |",
        f"| - unanswerable abstained | {r.unanswerable_abstained}/{r.n_unanswerable} |",
    ]
    return "\n".join(lines)
