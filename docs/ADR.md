# Architecture Decision Records — rag-evals-kit

Short, dated records of the decisions that shaped the design. Each lists the context, the
decision, and the trade-off accepted.

## ADR-001: Offline-first via a deterministic hashing embedder
**Context.** Embedding APIs cost money, need keys, and (across versions) are not bit-stable. A
RAG eval kit whose numbers cannot be reproduced is worthless.
**Decision.** The default embedder is a feature-hashing TF-IDF embedder using a stable hash
(`blake2b`, not Python's salted `hash()`), so the CLI, tests, demo, and CI run with no network
and no key, and every published number is regenerable with one command.
**Trade-off.** It is lexical, not semantic (no synonym understanding), so the demo does not
prove production embedding quality — but the interface is identical to a real model's, so the
BYO-key OpenAI embedder is a one-line swap.

## ADR-002: Metrics are pure functions with hand-computed golden tests
**Context.** RAG quality claims are usually hand-wavy. The thing that makes evals trustworthy
is that the metric definitions are auditable.
**Decision.** Every retrieval and answer metric (recall@k, MRR, nDCG@k, DCG, AP, groundedness,
coverage) is a pure function over plain inputs with no I/O, randomness, or wall-clock, and each
has a hand-computed expected-value test.
**Trade-off.** More functions and tests, but the metrics are bit-stable, auditable, and ~100%
covered — and a reviewer can verify each formula in seconds.

## ADR-003: Hybrid retrieval fused with Reciprocal Rank Fusion (not score blending)
**Context.** Lexical (BM25) and dense (cosine) scores live on incomparable scales — BM25 is an
unbounded sum of idf terms, cosine sits in [-1, 1]. Blending raw scores requires per-corpus
calibration that silently breaks.
**Decision.** Default fusion is **RRF**, which combines lists by *rank*, so the scales never
need calibrating. A weighted min-max score fuser (mirroring the 0.3/0.7 lexical/dense merge
from the production OER retriever) is provided as an alternative.
**Trade-off.** RRF discards score magnitude (a barely-relevant rank-1 and a strongly-relevant
rank-1 contribute equally); in exchange it is robust and parameter-light.

## ADR-004: A grounding gate that abstains, gated by IDF-weighted coverage
**Context.** The fastest way to lose trust in a RAG system is a confident answer to a question
the corpus cannot support. Plain term overlap does not catch this: almost every question shares
the product name with the corpus, so off-topic questions still "overlap".
**Decision.** The generator abstains ("I don't know") when the **IDF-weighted** coverage of the
question's terms by the retrieved context is below a floor — so the rare, *discriminative* terms
("Enterprise", "Slack", "passwords") must actually be present. A secondary groundedness gate
guards the answer text. This is the negative-control / no-match-rather-than-hallucinate
discipline from the production OER safety gate.
**Trade-off.** Coverage is a transparent heuristic, not a learned answerability classifier; the
threshold is tuned on (and measured against) the shipped synthetic set, so it is a floor for
this corpus, not a universal answerability guarantee.

## ADR-005: Eval quality is gated in CI (retrieval + groundedness + abstention)
**Context.** Eval design is the strongest signal of real RAG work, and a silent retrieval or
gate regression would corrupt every answer.
**Decision.** `ragkit eval` grades retrieval (recall@k/MRR/nDCG@k), answer groundedness, and
abstention correctness against a labeled QA set — including questions designed to be
unanswerable — and exits non-zero below the gate; CI runs it on every push/PR. Thresholds are
floors set *below* the measured values with margin.
**Trade-off.** The labeled set is small and curated (20 questions); the gate proves
non-regression and discipline, not production accuracy on arbitrary corpora.

## ADR-006: A deterministic extractive generator, with an optional LLM behind the same gate
**Context.** An LLM writes fluent answers but can drift from context (hallucinate); a learned
generator also costs money, adds non-determinism, and cannot run in CI.
**Decision.** Ship a deterministic extractive generator as the default and CI-graded path. The
optional `LLMGenerator` takes an injected `Completion` callable and runs the **same**
groundedness gate on the model's output — overriding an ungrounded answer with abstention.
Tests inject a fake completion, so the gate is covered without a network or key.
**Trade-off.** The extractive generator returns copied sentences, not synthesized prose (and is
grounded by construction); the LLM path gives fluency but is opt-in and BYO-key.

## ADR-007: In-memory numpy vector store; in-repo BM25 (no heavy deps)
**Context.** A starter kit should be cloneable and trustworthy without a build farm or a vector
DB. FAISS/pgvector and `rank-bm25` add weight and platform friction.
**Decision.** The dense store is brute-force numpy cosine over an in-memory matrix; BM25 is a
small, correct Okapi implementation in-repo. Runtime deps stay minimal (numpy, pydantic, typer,
rich, httpx).
**Trade-off.** Brute-force cosine is O(N) per query and the corpus must fit in memory; an ANN
index and a persistent store are on the roadmap behind the same interface.

## ADR-008: `uv` + `hatchling`, src layout, Python 3.11+
**Context.** Reproducible installs and a clean package boundary matter for a tool meant to be
cloned and trusted.
**Decision.** `uv` with a committed `uv.lock`, `hatchling` build backend, a `src/` layout, and
synthetic data packaged inside `ragkit.data` (resolved via `importlib.resources`) so the kit
works after `pip install`. `StrEnum`-based model requires 3.11+.
**Trade-off.** Drops Python 3.10; in exchange, modern typing and `StrEnum` simplify the model.
