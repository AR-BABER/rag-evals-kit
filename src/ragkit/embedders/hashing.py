"""Deterministic, offline, dependency-light embedder — the default and what CI uses.

This is a *hashing* (feature-hashing / "hashing trick") bag-of-words embedder with TF-IDF
weighting. Each token is hashed into one of ``dim`` buckets with a hashed sign, weighted by
``tf * idf`` over the indexed corpus, then the vector is L2-normalized. Cosine similarity
between these vectors is a real dense-vector signal (it captures term co-occurrence and
down-weights ubiquitous words) while being fully reproducible with no model download and no
network — so every published number in this repo is regenerable with one command.

It is *not* a semantic embedder: it has no notion of synonyms, so "car" and "automobile"
are orthogonal. The interface is identical to a real model's, so swapping in the BYO-key
``openai`` embedder changes only the constructor (see ``embedders/_openai.py``).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from ragkit.embedders.base import l2_normalize
from ragkit.models import tokenize

_DEFAULT_DIM = 256


def _bucket_and_sign(token: str, dim: int) -> tuple[int, float]:
    """Map a token to a (bucket, sign) pair via a stable hash (blake2b, not Python ``hash``).

    Python's built-in ``hash`` is salted per-process, which would make embeddings differ
    between runs; blake2b keeps them bit-stable across processes and machines.
    """
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    bucket = value % dim
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return bucket, sign


class HashingEmbedder:
    """Feature-hashing TF-IDF embedder. Call :meth:`fit` to learn IDF, then :meth:`embed`."""

    name = "hashing"

    def __init__(self, dim: int = _DEFAULT_DIM):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._idf: dict[str, float] = {}
        self._default_idf = 1.0
        self._fitted = False

    def fit(self, texts: list[str]) -> HashingEmbedder:
        """Learn smoothed inverse-document-frequency weights from a corpus of texts."""
        n_docs = len(texts)
        df: Counter[str] = Counter()
        for text in texts:
            for token in set(tokenize(text)):
                df[token] += 1
        # Smoothed IDF: log((N + 1) / (df + 1)) + 1  (always positive).
        self._idf = {
            token: math.log((n_docs + 1) / (count + 1)) + 1.0 for token, count in df.items()
        }
        # Unseen tokens (e.g. in a query) get the max-rarity weight.
        self._default_idf = math.log((n_docs + 1) / 1) + 1.0 if n_docs else 1.0
        self._fitted = True
        return self

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        counts = Counter(tokenize(text))
        for token, tf in counts.items():
            idf = self._idf.get(token, self._default_idf)
            bucket, sign = _bucket_and_sign(token, self.dim)
            vec[bucket] += sign * tf * idf
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts into an ``(n, dim)`` array of L2-normalized row vectors."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._embed_one(t) for t in texts])
        return l2_normalize(matrix)
