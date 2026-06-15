from __future__ import annotations

from ragkit.models import Chunk, ScoredChunk
from ragkit.rerank import IdentityReranker, LexicalReranker, _contains_phrase


def _sc(chunk_id: str, text: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(chunk_id=chunk_id, doc_id="d", index=0, text=text), score=score)


def test_identity_reranker_preserves_order():
    cands = [_sc("a", "x"), _sc("b", "y"), _sc("c", "z")]
    out = IdentityReranker().rerank("q", cands, top_k=2)
    assert [c.chunk_id for c in out] == ["a", "b"]


def test_lexical_reranker_promotes_higher_coverage():
    cands = [
        _sc("low", "this text mentions only dogs and nothing else here", 0.9),
        _sc("high", "the fast brown fox jumps over the lazy dog quickly", 0.1),
    ]
    out = LexicalReranker().rerank("fast brown fox", cands, top_k=2)
    # 'high' covers all three query terms; it should be promoted despite a lower input score.
    assert out[0].chunk_id == "high"
    assert out[0].stage == "rerank"


def test_lexical_reranker_phrase_bonus():
    cands = [
        _sc("scattered", "fox brown the fast somewhere in the sentence", 0.5),
        _sc("phrase", "the fast brown fox is here", 0.5),
    ]
    out = LexicalReranker().rerank("fast brown fox", cands, top_k=2)
    assert out[0].chunk_id == "phrase"  # contiguous phrase match wins the bonus


def test_lexical_reranker_empty_query():
    out = LexicalReranker().rerank("", [_sc("a", "text")], top_k=1)
    assert out[0].score == 0.0


def test_lexical_reranker_handles_empty_chunk():
    # A chunk with no tokens must score 0.0 and not raise.
    out = LexicalReranker().rerank("query", [_sc("a", "   ")], top_k=1)
    assert out[0].score == 0.0


def test_contains_phrase():
    assert _contains_phrase(["the", "fast", "fox"], ["fast", "fox"])
    assert not _contains_phrase(["fast", "the", "fox"], ["fast", "fox"])
    assert not _contains_phrase(["a"], ["fast", "fox"])  # query longer than doc
