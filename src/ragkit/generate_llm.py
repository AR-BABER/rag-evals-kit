"""Optional LLM generator (bring-your-own-key) guarded by the same grounding gate.

A real LLM can write fluent answers but can also *drift* from the retrieved context — the
exact failure the grounding gate exists to catch. This generator is injected with a
``Completion`` callable (a thin function that calls a chat model), prompts it to answer
*only* from the supplied context, and then runs the **same** ``groundedness`` gate as the
extractive generator: if the model's answer is not sufficiently supported by the cited
chunks, ragkit overrides it with the abstention message rather than serving a possible
hallucination.

It is opt-in (needs a key) and excluded from CI/coverage; tests exercise it with a fake
``Completion`` so the gate logic is covered without a network or key.
"""

from __future__ import annotations

from typing import Protocol

from ragkit.generate import ABSTAIN_TEXT, GroundingConfig, groundedness
from ragkit.models import Answer, AnswerStatus, ScoredChunk

_SYSTEM_PROMPT = (
    "You are a retrieval-augmented assistant. Answer the question using ONLY the numbered "
    "context passages. If the context does not contain the answer, reply exactly with: "
    f'"{ABSTAIN_TEXT}" Do not use outside knowledge.'
)


class Completion(Protocol):
    """A chat-completion callable: (system, user) -> answer text. Injected, so it is mockable."""

    def __call__(self, system: str, user: str) -> str: ...


def build_prompt(question: str, retrieved: list[ScoredChunk]) -> str:
    """Render the numbered-context user prompt fed to the model."""
    lines = ["Context:"]
    for i, sc in enumerate(retrieved, start=1):
        lines.append(f"[{i}] {sc.chunk.text}")
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


class LLMGenerator:
    """Calls an injected ``Completion``, then enforces the grounding gate on its output."""

    def __init__(self, completion: Completion, config: GroundingConfig | None = None):
        self._completion = completion
        self.config = config or GroundingConfig()

    def generate(self, question: str, retrieved: list[ScoredChunk]) -> Answer:
        if not retrieved:
            return self._abstain(question)
        user = build_prompt(question, retrieved)
        text = (self._completion(_SYSTEM_PROMPT, user) or "").strip()

        if not text or text == ABSTAIN_TEXT:
            return self._abstain(question)

        context_texts = [sc.chunk.text for sc in retrieved]
        support = groundedness(text, context_texts)
        if support < self.config.min_groundedness:
            # The model answered, but not from the context -> override to abstain (safety).
            return self._abstain(question)

        return Answer(
            question=question,
            text=text,
            status=AnswerStatus.ANSWERED,
            support_score=round(support, 4),
            cited_chunk_ids=[sc.chunk_id for sc in retrieved],
        )

    def _abstain(self, question: str) -> Answer:
        return Answer(question=question, text=ABSTAIN_TEXT, status=AnswerStatus.ABSTAINED)


def openai_completion(model: str = "gpt-4o-mini") -> Completion:
    """Build a ``Completion`` backed by the OpenAI chat API (BYO key, host-allowlisted)."""
    import os

    import httpx

    from ragkit.embedders.base import EmbedderError, assert_allowed

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EmbedderError("OPENAI_API_KEY is not set; cannot use the openai generator")
    host = "api.openai.com"
    assert_allowed(host)

    def _complete(system: str, user: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        headers = {"Authorization": f"Bearer {key}"}
        with httpx.Client(base_url=f"https://{host}", timeout=httpx.Timeout(60.0)) as client:
            resp = client.post("/v1/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    return _complete
