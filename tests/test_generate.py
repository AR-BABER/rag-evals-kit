from __future__ import annotations

import math

from ragkit.generate import (
    ABSTAIN_TEXT,
    ExtractiveGenerator,
    GroundingConfig,
    corpus_idf,
    coverage_score,
    groundedness,
)
from ragkit.models import AnswerStatus, Chunk, ScoredChunk


def _sc(chunk_id: str, text: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(chunk_id=chunk_id, doc_id="d", index=0, text=text), score=score)


# --- groundedness (golden) -------------------------------------------------------------


def test_groundedness_fully_supported():
    assert groundedness("the fast dog", ["a fast dog ran"]) == 1.0  # 'fast','dog' both present


def test_groundedness_partial():
    # content tokens of answer: 'fast', 'cheetah' ; only 'fast' in context -> 0.5
    assert math.isclose(groundedness("a fast cheetah", ["fast cars"]), 0.5, rel_tol=1e-9)


def test_groundedness_none_supported():
    assert groundedness("quantum physics", ["cooking recipes here"]) == 0.0


def test_groundedness_empty_answer():
    assert groundedness("the", ["anything"]) == 0.0  # only a stopword -> no content tokens


# --- coverage_score (the abstention gate signal) ---------------------------------------


def test_coverage_unweighted():
    # content terms: 'price','enterprise','plan' ; context has 'plan' only -> 1/3
    cov = coverage_score("price of enterprise plan", ["the team plan costs money"])
    assert math.isclose(cov, 1 / 3, rel_tol=1e-9)


def test_coverage_idf_weights_rare_terms():
    # 'plan' appears in every doc (common -> low idf); 'unicorn' in one (rare -> high idf).
    texts = ["the team plan here", "another plan exists", "plan three", "the rare unicorn"]
    idf = corpus_idf(texts)
    assert idf["unicorn"] > idf["plan"]
    # context has the common term but not the discriminative one -> coverage well below 0.5.
    cov = coverage_score("unicorn plan", ["the plan only is here"], idf)
    assert cov < 0.5


# --- ExtractiveGenerator abstention ----------------------------------------------------


def test_generator_answers_when_supported():
    idf = corpus_idf(["passwords are stored as salted hashes never plain text"])
    gen = ExtractiveGenerator(idf=idf)
    ctx = [_sc("s0", "Passwords are stored as salted hashes, never plain text.")]
    ans = gen.generate("How are passwords stored?", ctx)
    assert ans.status is AnswerStatus.ANSWERED
    assert "salted hashes" in ans.text
    assert ans.cited_chunk_ids == ["s0"]
    assert ans.support_score == 1.0


def test_generator_abstains_when_topic_absent():
    idf = corpus_idf(["passwords are stored as salted hashes"])
    gen = ExtractiveGenerator(idf=idf)
    ctx = [_sc("s0", "Passwords are stored as salted hashes.")]
    ans = gen.generate("What is the price of the enterprise plan?", ctx)
    assert ans.status is AnswerStatus.ABSTAINED
    assert ans.text == ABSTAIN_TEXT
    assert ans.cited_chunk_ids == []


def test_generator_abstains_on_empty_context():
    ans = ExtractiveGenerator().generate("anything at all", [])
    assert ans.abstained


def test_grounding_config_threshold_is_respected():
    # A high coverage floor forces abstention even on a topically-related question.
    idf = corpus_idf(["the cat sat on the mat"])
    strict = ExtractiveGenerator(GroundingConfig(min_coverage=0.99), idf=idf)
    ctx = [_sc("s0", "The cat sat on the mat.")]
    # question shares only some terms -> coverage < 0.99 -> abstain
    ans = strict.generate("where did the small cat sleep last night", ctx)
    assert ans.abstained
