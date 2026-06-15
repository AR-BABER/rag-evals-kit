"""ragkit — a production-RAG starter kit with a real eval harness.

Pipeline: corpus loader -> chunker -> hybrid retrieval (BM25 + dense, fused) -> reranker ->
grounded, abstaining generator. Everything runs offline and deterministically by default;
real embedders/LLMs are bring-your-own-key.
"""

from ragkit.models import (
    Answer,
    AnswerStatus,
    Chunk,
    Document,
    ScoredChunk,
)

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "AnswerStatus",
    "Chunk",
    "Document",
    "ScoredChunk",
    "__version__",
]
