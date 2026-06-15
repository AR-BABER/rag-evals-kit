from __future__ import annotations

import pytest

from ragkit.chunking import chunk_corpus, chunk_document
from ragkit.models import Document


def test_short_document_is_single_chunk():
    doc = Document(doc_id="d", text="just a few words here")
    chunks = chunk_document(doc, chunk_size=60, overlap=15)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "d#0"
    assert chunks[0].text == "just a few words here"


def test_chunk_ids_are_stable_and_sequential():
    text = " ".join(f"w{i}" for i in range(25))
    doc = Document(doc_id="d", text=text)
    chunks = chunk_document(doc, chunk_size=10, overlap=2)
    assert [c.chunk_id for c in chunks] == ["d#0", "d#1", "d#2"]
    assert all(c.doc_id == "d" for c in chunks)


def test_overlap_words_are_shared_between_adjacent_chunks():
    text = " ".join(f"w{i}" for i in range(20))
    doc = Document(doc_id="d", text=text)
    chunks = chunk_document(doc, chunk_size=10, overlap=3)
    # step = 10 - 3 = 7 ; chunk1 starts at word index 7
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert first_words[7:] == second_words[:3]  # the 3-word overlap


def test_empty_document_yields_no_chunks():
    assert chunk_document(Document(doc_id="d", text="   ")) == []


def test_overlap_clamped_to_avoid_infinite_loop():
    text = " ".join(f"w{i}" for i in range(30))
    doc = Document(doc_id="d", text=text)
    # overlap >= chunk_size would never advance; it must be clamped and still terminate.
    chunks = chunk_document(doc, chunk_size=5, overlap=99)
    assert len(chunks) >= 1
    assert chunks[0].chunk_id == "d#0"


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_document(Document(doc_id="d", text="x y z"), chunk_size=0)


def test_chunk_corpus_preserves_document_order():
    docs = [
        Document(doc_id="a", text="alpha beta"),
        Document(doc_id="b", text="gamma delta"),
    ]
    chunks = chunk_corpus(docs)
    assert [c.chunk_id for c in chunks] == ["a#0", "b#0"]
