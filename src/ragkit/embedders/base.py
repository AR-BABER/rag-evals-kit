"""Embedder interface + the SSRF allowlist shared by every live embedder.

An ``Embedder`` maps texts to L2-normalized dense vectors. The default ``hashing``
embedder is deterministic and offline; live embedders (OpenAI) are bring-your-own-key and
only ever call a fixed allowlist of hosts.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

# Outbound calls are only ever made to these fixed hosts. No user-supplied URL is fetched
# at runtime — this is the SSRF posture documented in SPECS §7 (mirrors the production
# host-allowlist discipline; never let an embedding backend become an open proxy).
ALLOWED_HOSTS: frozenset[str] = frozenset({"api.openai.com"})


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot be constructed or a live call fails."""


@runtime_checkable
class Embedder(Protocol):
    """Maps a list of texts to a 2-D ``float32`` array of L2-normalized row vectors."""

    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization, safe against zero vectors (norm clamped to 1)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def assert_allowed(host: str) -> None:
    """Guard every outbound base URL against the allowlist (defense in depth)."""
    if host not in ALLOWED_HOSTS:
        raise EmbedderError(f"refusing to call non-allowlisted host: {host!r}")
