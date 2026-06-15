from __future__ import annotations

import numpy as np
import pytest

from ragkit.embedders import EMBEDDER_NAMES, HashingEmbedder, get_embedder
from ragkit.embedders.base import EmbedderError, assert_allowed, l2_normalize


def test_hashing_embedder_is_deterministic():
    a = HashingEmbedder(dim=128).fit(["the cat", "the dog"]).embed(["the cat"])
    b = HashingEmbedder(dim=128).fit(["the cat", "the dog"]).embed(["the cat"])
    assert np.allclose(a, b)  # bit-stable across instances (blake2b, not salted hash())


def test_hashing_embedder_vectors_are_unit_norm():
    emb = HashingEmbedder(dim=128).fit(["alpha beta gamma", "beta delta"])
    vecs = emb.embed(["alpha beta", "delta"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_hashing_embedder_similar_texts_have_higher_cosine():
    emb = HashingEmbedder(dim=512).fit(
        ["cats and dogs are pets", "the stock market fell sharply today"]
    )
    q = emb.embed(["pets like cats"])[0]
    pets = emb.embed(["cats and dogs are pets"])[0]
    market = emb.embed(["the stock market fell sharply today"])[0]
    assert float(q @ pets) > float(q @ market)


def test_hashing_embedder_empty_input():
    emb = HashingEmbedder(dim=32)
    out = emb.embed([])
    assert out.shape == (0, 32)


def test_hashing_embedder_rejects_bad_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


def test_l2_normalize_handles_zero_vector():
    out = l2_normalize(np.zeros((1, 4), dtype=np.float32))
    assert np.all(out == 0.0)  # zero stays zero (norm clamped to 1, no NaN)


def test_get_embedder_default_is_hashing():
    emb = get_embedder()
    assert emb.name == "hashing"
    assert "hashing" in EMBEDDER_NAMES


def test_get_embedder_unknown_raises():
    with pytest.raises(EmbedderError):
        get_embedder("nope")


def test_get_embedder_openai_without_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EmbedderError):
        get_embedder("openai")


def test_allowlist_guard():
    assert_allowed("api.openai.com")  # no raise
    with pytest.raises(EmbedderError):
        assert_allowed("evil.example.com")
