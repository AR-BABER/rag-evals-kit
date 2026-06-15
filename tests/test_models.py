from __future__ import annotations

import pytest

from ragkit.models import Answer, AnswerStatus, Chunk, tokenize


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello, World!", ["hello", "world"]),
        ("twelve dollars/user", ["twelve", "dollars", "user"]),
        ("CamelCase and 123", ["camelcase", "and", "123"]),
        ("   ", []),
        ("a-b_c", ["a", "b", "c"]),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_chunk_tokens_property():
    chunk = Chunk(chunk_id="d#0", doc_id="d", index=0, text="The cat, the dog.")
    assert chunk.tokens == ["the", "cat", "the", "dog"]


def test_answer_abstained_flag():
    a = Answer(question="q", text="I don't know", status=AnswerStatus.ABSTAINED)
    assert a.abstained
    b = Answer(question="q", text="an answer", status=AnswerStatus.ANSWERED)
    assert not b.abstained


def test_answer_support_score_is_bounded():
    with pytest.raises(ValueError):
        Answer(question="q", text="x", support_score=1.5)


def test_chunk_index_must_be_non_negative():
    with pytest.raises(ValueError):
        Chunk(chunk_id="d#-1", doc_id="d", index=-1, text="x")


def test_scored_chunk_id_delegates():
    chunk = Chunk(chunk_id="d#3", doc_id="d", index=3, text="t")
    from ragkit.models import ScoredChunk

    sc = ScoredChunk(chunk=chunk, score=0.5)
    assert sc.chunk_id == "d#3"
