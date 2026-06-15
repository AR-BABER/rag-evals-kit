"""Chunker: split a ``Document`` into overlapping ``Chunk`` units.

A word-window chunker with configurable size and overlap. Pure and deterministic: the
same document always yields the same chunks with the same stable ``chunk_id``s, so the
eval harness can reference gold-relevant chunks by id. (The production OER work this
generalizes used a similar fixed-window splitter; heading-aware chunking is on the
roadmap — see SPECS.md §9.)
"""

from __future__ import annotations

from ragkit.models import Chunk, Document


def chunk_document(doc: Document, *, chunk_size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Split one document into word-window chunks of ``chunk_size`` words with ``overlap``.

    ``chunk_size`` and ``overlap`` are measured in whitespace-separated words. A document
    shorter than one window becomes a single chunk. ``overlap`` is clamped to keep the
    window advancing (avoids an infinite loop).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))
    step = chunk_size - overlap

    words = doc.text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    index = 0
    start = 0
    while start < len(words):
        window = words[start : start + chunk_size]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{index}",
                doc_id=doc.doc_id,
                text=" ".join(window),
                index=index,
                title=doc.title,
            )
        )
        index += 1
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def chunk_corpus(docs: list[Document], *, chunk_size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Chunk every document in a corpus, preserving order."""
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return out
