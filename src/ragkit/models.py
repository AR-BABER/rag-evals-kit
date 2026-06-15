"""Domain model for ragkit.

Pure data types with no I/O. These are the normalized units that flow through the RAG
pipeline: a corpus loader emits ``Document`` objects, the chunker turns each into
``Chunk`` objects, retrieval ranks them into ``ScoredChunk`` objects, the reranker
reorders them, and the generator turns the top chunks plus the question into an
``Answer`` (which may *abstain* when the context does not support a grounded reply).
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document in the corpus, before chunking."""

    doc_id: str
    title: str = ""
    text: str
    source: str | None = None


class Chunk(BaseModel):
    """A retrievable unit of text produced by the chunker.

    ``chunk_id`` is stable and deterministic (``{doc_id}#{index}``) so the eval harness
    can reference gold-relevant chunks by id.
    """

    chunk_id: str
    doc_id: str
    text: str
    index: int = Field(ge=0, description="0-based position of the chunk within its document")
    title: str = ""

    @property
    def tokens(self) -> list[str]:
        """Lowercased alphanumeric tokens — the lexical unit shared by BM25 and grounding."""
        return tokenize(self.text)


class ScoredChunk(BaseModel):
    """A chunk paired with a retrieval/rerank score and the stage that produced it."""

    chunk: Chunk
    score: float
    stage: str = "retrieval"

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


class AnswerStatus(StrEnum):
    """Whether the generator produced a grounded answer or abstained."""

    ANSWERED = "answered"
    ABSTAINED = "abstained"  # the grounding gate found no sufficient support


class Answer(BaseModel):
    """The generator's output for one question.

    ``status`` is ``ABSTAINED`` (text == the configured "I don't know" message) when the
    grounding gate decides the retrieved context does not support an answer — the
    anti-hallucination control that the eval harness scores on unanswerable questions.
    """

    question: str
    text: str
    status: AnswerStatus = AnswerStatus.ANSWERED
    support_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of the answer's content tokens supported by the cited context.",
    )
    cited_chunk_ids: list[str] = Field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.status is AnswerStatus.ABSTAINED


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics. The single tokenizer used everywhere.

    Pure and deterministic — BM25 term statistics, the grounding overlap check, and the
    metrics all share this so results are bit-stable and mutually consistent.
    """
    token: list[str] = []
    out: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            out.append("".join(token))
            token = []
    if token:
        out.append("".join(token))
    return out
