"""Shared fixtures: a tiny, hand-computable corpus for golden tests."""

from __future__ import annotations

import pytest

from ragkit.models import Chunk, Document


@pytest.fixture
def tiny_docs() -> list[Document]:
    """Four short documents whose chunking and retrieval are easy to reason about."""
    return [
        Document(doc_id="cat", title="Cats", text="The cat sat on the warm mat by the door."),
        Document(doc_id="dog", title="Dogs", text="A loyal dog ran fast across the green park."),
        Document(doc_id="fish", title="Fish", text="The goldfish swims in a small glass bowl."),
        Document(doc_id="bird", title="Birds", text="A bright bird sang loudly in the tall tree."),
    ]


@pytest.fixture
def tiny_chunks() -> list[Chunk]:
    """Four single-chunk documents (each text < one window) for index-level golden tests."""
    return [
        Chunk(chunk_id="c0", doc_id="cat", index=0, text="the cat sat on the mat"),
        Chunk(chunk_id="c1", doc_id="dog", index=0, text="the dog ran in the park"),
        Chunk(chunk_id="c2", doc_id="fish", index=0, text="the fish swims in the bowl"),
        Chunk(chunk_id="c3", doc_id="cat2", index=0, text="a cat and a dog play together"),
    ]
