"""Generator + the anti-hallucination grounding gate.

The default ``ExtractiveGenerator`` is deterministic and offline: it composes an answer from
the best-supported retrieved sentence(s) and abstains ("I don't know") when the retrieved
context does not actually support an answer. This is the negative-control / anti-hallucination
idea from the production OER work, where a deterministic threshold gate refused to force a
match rather than hallucinate one.

The gate has two parts:

1. *Retrieval-side coverage gate (primary).* It is not enough that the question shares some
   words with the corpus — almost everything mentions the product name. So coverage is
   weighted by inverse document frequency: the rare, *discriminative* query terms (the ones
   that actually pin down what is being asked, e.g. "Enterprise", "Slack", "passwords") must
   be present in the retrieved context. If the IDF-weighted coverage is below
   ``min_coverage``, the question is treated as unanswerable from this corpus -> abstain.
   This is what catches questions about facts the corpus simply does not contain.

2. *Answer-side groundedness gate (secondary).* The fraction of the drafted answer's content
   tokens that are supported by the cited context must be >= ``min_groundedness``. The
   extractive generator copies from context, so it passes by construction; the same gate also
   guards the optional LLM generator (``generate_llm.py``), which can drift.

An IDF table can be supplied (the pipeline fits one on the corpus); without it, coverage
falls back to unweighted term overlap.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ragkit.models import Answer, AnswerStatus, ScoredChunk, tokenize

ABSTAIN_TEXT = "I don't know based on the provided context."

# Content-word filter: ignore ubiquitous stop/function words so coverage and groundedness
# reflect substantive overlap, not glue words. Includes interrogatives and modal verbs that
# carry no topical signal (e.g. "how", "can", "does").
# fmt: off
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does", "for",
    "from", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "many", "may",
    "much", "of", "on", "or", "should", "that", "the", "their", "there", "these", "this",
    "to", "use", "used", "using", "was", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
})
# fmt: on

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class GroundingConfig:
    """Thresholds for the grounding gate (the abstention controls).

    Defaults are floors chosen with margin from the measured separation on the shipped QA
    set: answerable questions score IDF-coverage ~0.42-1.0, unanswerable ~0.18-0.37, so a
    ``min_coverage`` of 0.40 cleanly separates them.
    """

    min_coverage: float = 0.40  # min IDF-weighted query-term coverage to attempt an answer
    min_groundedness: float = 0.66  # min fraction of answer content tokens found in context
    max_sentences: int = 1  # how many supporting sentences to compose into the answer


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOPWORDS]


def groundedness(answer_text: str, context_texts: list[str]) -> float:
    """Fraction of the answer's *content* tokens that appear in the cited context.

    1.0 means every substantive token in the answer is backed by retrieved text; 0.0 means
    none is. Pure and deterministic, so it has a hand-computed golden test.
    """
    answer_tokens = _content_tokens(answer_text)
    if not answer_tokens:
        return 0.0
    context_vocab: set[str] = set()
    for text in context_texts:
        context_vocab.update(_content_tokens(text))
    supported = sum(1 for t in answer_tokens if t in context_vocab)
    return supported / len(answer_tokens)


def coverage_score(
    question: str, context_texts: list[str], idf: dict[str, float] | None = None
) -> float:
    """IDF-weighted fraction of the question's content terms present in the context.

    With an ``idf`` table, each distinct query content term is weighted by its corpus IDF, so
    rare/discriminative terms dominate and ubiquitous ones (the product name) barely count.
    Without it, this is plain unweighted coverage. Pure and deterministic.
    """
    q_terms = list(dict.fromkeys(_content_tokens(question)))
    if not q_terms:
        return 0.0
    context_vocab: set[str] = set()
    for text in context_texts:
        context_vocab.update(_content_tokens(text))

    def weight(term: str) -> float:
        return idf.get(term, max(idf.values(), default=1.0)) if idf else 1.0

    total = sum(weight(t) for t in q_terms)
    covered = sum(weight(t) for t in q_terms if t in context_vocab)
    return covered / total if total else 0.0


def corpus_idf(texts: list[str]) -> dict[str, float]:
    """Smoothed inverse document frequency of each content token over a corpus of texts."""
    n_docs = len(texts)
    df: Counter[str] = Counter()
    for text in texts:
        for term in set(_content_tokens(text)):
            df[term] += 1
    return {term: math.log((n_docs + 1) / (count + 1)) + 1.0 for term, count in df.items()}


def _question_overlap(question: str, chunk_text: str, idf: dict[str, float] | None = None) -> float:
    """IDF-weighted fraction of the question's content terms present in a sentence/chunk.

    Identical math to ``coverage_score`` but used to *rank candidate sentences*: weighting by
    IDF means a sentence sharing a rare, discriminative term ("passwords") outranks one that
    only shares ubiquitous terms (the product/company name), which is what makes the
    extractive generator pick the sentence that actually answers the question.
    """
    q_terms = list(dict.fromkeys(_content_tokens(question)))
    if not q_terms:
        return 0.0
    c = set(_content_tokens(chunk_text))

    def weight(term: str) -> float:
        return idf.get(term, max(idf.values(), default=1.0)) if idf else 1.0

    total = sum(weight(t) for t in q_terms)
    covered = sum(weight(t) for t in q_terms if t in c)
    return covered / total if total else 0.0


class ExtractiveGenerator:
    """Compose an answer from the best-supported retrieved sentences, with a grounding gate."""

    def __init__(self, config: GroundingConfig | None = None, idf: dict[str, float] | None = None):
        self.config = config or GroundingConfig()
        self.idf = idf

    def generate(self, question: str, retrieved: list[ScoredChunk]) -> Answer:
        cfg = self.config
        if not retrieved:
            return self._abstain(question)

        context_texts = [sc.chunk.text for sc in retrieved]

        # Primary gate: are the discriminative query terms even present in the context?
        coverage = coverage_score(question, context_texts, self.idf)
        if coverage < cfg.min_coverage:
            return self._abstain(question)

        # Rank candidate sentences by IDF-weighted overlap with the question, compose the best.
        sentences: list[tuple[float, str, str]] = []  # (overlap, sentence, chunk_id)
        for sc in retrieved:
            for sentence in _SENTENCE_SPLIT.split(sc.chunk.text.strip()):
                sentence = sentence.strip()
                if not sentence:
                    continue
                score = _question_overlap(question, sentence, self.idf)
                sentences.append((score, sentence, sc.chunk_id))

        sentences.sort(key=lambda t: (-t[0], t[2]))
        if not sentences or sentences[0][0] <= 0.0:
            return self._abstain(question)

        chosen = sentences[: cfg.max_sentences]
        answer_text = " ".join(s for _, s, _ in chosen)
        cited_ids = list(dict.fromkeys(cid for _, _, cid in chosen))
        cited_texts = [sc.chunk.text for sc in retrieved if sc.chunk_id in set(cited_ids)]

        # Secondary gate: the composed answer must be grounded in its cited context.
        support = groundedness(answer_text, cited_texts)
        if support < cfg.min_groundedness:
            return self._abstain(question)

        return Answer(
            question=question,
            text=answer_text,
            status=AnswerStatus.ANSWERED,
            support_score=round(support, 4),
            cited_chunk_ids=cited_ids,
        )

    def _abstain(self, question: str) -> Answer:
        return Answer(
            question=question,
            text=ABSTAIN_TEXT,
            status=AnswerStatus.ABSTAINED,
            support_score=0.0,
            cited_chunk_ids=[],
        )
