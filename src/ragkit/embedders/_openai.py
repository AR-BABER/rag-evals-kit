"""Live OpenAI embedder (bring-your-own-key) over httpx.

Calls the OpenAI embeddings API and L2-normalizes the result so it is a drop-in for the
offline ``HashingEmbedder``. Exercised only when ``OPENAI_API_KEY`` is set; CI does not run
it (no key, no network), so it is excluded from coverage. The base URL targets a fixed,
allowlisted host (see ``base.ALLOWED_HOSTS``) — no user-supplied URL is fetched.

Request/response shapes track the OpenAI embeddings API as of early 2026; verify against
the current docs before relying on a specific field path.
"""

from __future__ import annotations

import os

import httpx
import numpy as np

from ragkit.embedders.base import EmbedderError, assert_allowed, l2_normalize

_TIMEOUT = httpx.Timeout(60.0)
_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


class OpenAIEmbedder:
    """OpenAI ``/v1/embeddings`` adapter. ``fit`` is a no-op (the model is pretrained)."""

    name = "openai"
    _host = "api.openai.com"

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.dim = _DIMS.get(model, 1536)
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise EmbedderError("OPENAI_API_KEY is not set; cannot use the openai embedder")
        self._key = key
        assert_allowed(self._host)

    def fit(self, texts: list[str]) -> OpenAIEmbedder:  # noqa: ARG002 - interface parity
        """No-op: a pretrained model needs no corpus IDF. Returns self for a uniform API."""
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {"Authorization": f"Bearer {self._key}"}
        payload = {"model": self.model, "input": texts}
        with httpx.Client(base_url=f"https://{self._host}", timeout=_TIMEOUT) as client:
            resp = client.post("/v1/embeddings", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        rows = [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]
        return l2_normalize(np.asarray(rows, dtype=np.float32))
