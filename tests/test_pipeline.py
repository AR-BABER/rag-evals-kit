from __future__ import annotations

from ragkit.models import Document
from ragkit.pipeline import RagPipeline, load_corpus


def test_load_corpus_is_synthetic_and_nonempty():
    docs = load_corpus()
    assert len(docs) >= 5
    assert all(isinstance(d, Document) for d in docs)


def test_pipeline_answers_known_question():
    pipe = RagPipeline.from_demo()
    result = pipe.query("How are passwords stored by Northwind Labs?")
    assert not result.answer.abstained
    assert "salted hashes" in result.answer.text
    # the password fact lives in the security document
    assert any(s.chunk_id.startswith("security") for s in result.reranked)


def test_pipeline_abstains_on_unanswerable_question():
    pipe = RagPipeline.from_demo()
    result = pipe.query("What is the price of the Enterprise plan?")
    assert result.answer.abstained


def test_pipeline_from_custom_corpus():
    docs = [
        Document(doc_id="x", text="The widget ships in red, green, and blue colours."),
        Document(doc_id="y", text="Returns are accepted within thirty days of purchase."),
    ]
    pipe = RagPipeline.from_corpus(docs)
    result = pipe.query("What colours does the widget ship in?")
    assert not result.answer.abstained
    assert "red" in result.answer.text


def test_pipeline_query_result_shape():
    pipe = RagPipeline.from_demo()
    result = pipe.query("Which export formats does Aurora Notes support?", retrieve_k=8, top_k=3)
    assert len(result.reranked) <= 3
    assert len(result.retrieved) <= 8
    assert result.question


def test_pipeline_weighted_fusion_runs():
    pipe = RagPipeline.from_demo(fusion="weighted")
    result = pipe.query("How does the sync engine retry a failed upload?")
    assert not result.answer.abstained
