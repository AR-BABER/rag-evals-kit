"""Pipeline: corpus loader -> chunker -> hybrid retrieval -> reranker -> grounded generator.

Wires the layers into one object. ``RagPipeline.from_corpus`` builds the chunk store and the
hybrid index (fitting the offline embedder's IDF on the chunk texts); ``query`` runs a single
question end-to-end and returns the retrieved chunks, the reranked chunks, and the (possibly
abstaining) ``Answer``.

Everything defaults to the offline, deterministic stack (hashing embedder + extractive
generator), so the demo, the tests, and CI run with no API key and no network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ragkit.chunking import chunk_corpus
from ragkit.embedders import get_embedder
from ragkit.embedders.base import Embedder
from ragkit.generate import ExtractiveGenerator, GroundingConfig, corpus_idf
from ragkit.models import Answer, Chunk, Document, ScoredChunk
from ragkit.rerank import LexicalReranker, Reranker
from ragkit.retrieval import HybridRetriever

_CORPUS_RESOURCE = "corpus.json"


@dataclass
class QueryResult:
    """Everything one question produced, for the CLI/eval to inspect."""

    question: str
    retrieved: list[ScoredChunk]
    reranked: list[ScoredChunk]
    answer: Answer


def load_corpus(path: str | Path | None = None) -> list[Document]:
    """Load the document corpus (defaults to the packaged synthetic corpus)."""
    if path is not None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        with resources.files("ragkit.data").joinpath(_CORPUS_RESOURCE).open(encoding="utf-8") as f:
            raw = json.load(f)
    return [Document(**doc) for doc in raw["documents"]]


class RagPipeline:
    """A built RAG pipeline over a fixed corpus."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        fusion: str = "rrf",
        reranker: Reranker | None = None,
        generator: ExtractiveGenerator | None = None,
        candidate_k: int = 20,
    ):
        self.chunks = chunks
        self.retriever = HybridRetriever(chunks, embedder, fusion=fusion, candidate_k=candidate_k)
        self.reranker = reranker or LexicalReranker()
        self.generator = generator or ExtractiveGenerator()

    @classmethod
    def from_corpus(
        cls,
        documents: list[Document],
        *,
        embedder_name: str = "hashing",
        chunk_size: int = 60,
        overlap: int = 15,
        fusion: str = "rrf",
        grounding: GroundingConfig | None = None,
    ) -> RagPipeline:
        """Chunk a corpus and build the index, fitting the offline embedder's IDF on it."""
        chunks = chunk_corpus(documents, chunk_size=chunk_size, overlap=overlap)
        embedder = get_embedder(embedder_name)
        # The hashing embedder learns IDF from the corpus; pretrained embedders no-op on fit.
        fit = getattr(embedder, "fit", None)
        if callable(fit):
            fit([c.text for c in chunks])
        # The grounding gate weights query-term coverage by the same corpus IDF.
        idf = corpus_idf([c.text for c in chunks])
        generator = ExtractiveGenerator(grounding, idf=idf)
        return cls(chunks, embedder, fusion=fusion, generator=generator)

    @classmethod
    def from_demo(cls, **kwargs) -> RagPipeline:
        """Build the pipeline over the packaged synthetic corpus."""
        return cls.from_corpus(load_corpus(), **kwargs)

    def query(self, question: str, *, retrieve_k: int = 10, top_k: int = 4) -> QueryResult:
        """Run one question end-to-end: retrieve -> rerank -> grounded generate."""
        retrieved = self.retriever.retrieve(question, top_k=retrieve_k)
        reranked = self.reranker.rerank(question, retrieved, top_k=top_k)
        answer = self.generator.generate(question, reranked)
        return QueryResult(question=question, retrieved=retrieved, reranked=reranked, answer=answer)
