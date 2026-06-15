from __future__ import annotations

from ragkit.generate import ABSTAIN_TEXT
from ragkit.generate_llm import LLMGenerator, build_prompt
from ragkit.models import AnswerStatus, Chunk, ScoredChunk


def _sc(chunk_id: str, text: str) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(chunk_id=chunk_id, doc_id="d", index=0, text=text), score=1.0)


class _FakeCompletion:
    """A stand-in for a chat model: returns a fixed string, ignoring the prompt."""

    def __init__(self, reply: str):
        self._reply = reply

    def __call__(self, system: str, user: str) -> str:
        return self._reply


def test_llm_generator_accepts_grounded_answer():
    ctx = [_sc("s0", "The Pro plan costs ten dollars per user when billed annually.")]
    gen = LLMGenerator(_FakeCompletion("The Pro plan costs ten dollars per user annually."))
    ans = gen.generate("How much is the Pro plan annually?", ctx)
    assert ans.status is AnswerStatus.ANSWERED
    assert "ten dollars" in ans.text
    assert ans.support_score > 0.9


def test_llm_generator_overrides_ungrounded_hallucination():
    # The model invents an unsupported answer -> the grounding gate forces abstention.
    ctx = [_sc("s0", "The Pro plan costs ten dollars per user when billed annually.")]
    gen = LLMGenerator(_FakeCompletion("Quantum tunnelling enables faster than light travel."))
    ans = gen.generate("How much is the Pro plan annually?", ctx)
    assert ans.status is AnswerStatus.ABSTAINED
    assert ans.text == ABSTAIN_TEXT


def test_llm_generator_passes_through_explicit_abstention():
    ctx = [_sc("s0", "Some unrelated context.")]
    gen = LLMGenerator(_FakeCompletion(ABSTAIN_TEXT))
    ans = gen.generate("Anything?", ctx)
    assert ans.abstained


def test_llm_generator_abstains_on_empty_context():
    gen = LLMGenerator(_FakeCompletion("anything"))
    assert gen.generate("q", []).abstained


def test_build_prompt_numbers_context():
    prompt = build_prompt("What colour?", [_sc("s0", "It is red."), _sc("s1", "Also blue.")])
    assert "[1] It is red." in prompt
    assert "[2] Also blue." in prompt
    assert "Question: What colour?" in prompt
