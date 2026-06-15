"""Embedder registry. ``hashing`` is offline and default; ``openai`` is bring-your-own-key."""

from __future__ import annotations

from ragkit.embedders.base import ALLOWED_HOSTS, Embedder, EmbedderError
from ragkit.embedders.hashing import HashingEmbedder

EMBEDDER_NAMES = ("hashing", "openai")


def get_embedder(name: str = "hashing", *, dim: int = 256, model: str | None = None) -> Embedder:
    """Construct an embedder by name.

    ``hashing`` is deterministic and offline (the default, and what CI uses). ``openai`` is
    imported lazily so the package works — and CI runs — without httpx round-trips or a key.
    """
    name = name.lower()
    if name == "hashing":
        return HashingEmbedder(dim=dim)

    from ragkit.embedders import _openai as live  # lazy: avoids import at startup

    if name == "openai":
        return live.OpenAIEmbedder(model=model) if model else live.OpenAIEmbedder()
    raise EmbedderError(f"unknown embedder {name!r}; choose from {EMBEDDER_NAMES}")


__all__ = [
    "ALLOWED_HOSTS",
    "EMBEDDER_NAMES",
    "Embedder",
    "EmbedderError",
    "HashingEmbedder",
    "get_embedder",
]
