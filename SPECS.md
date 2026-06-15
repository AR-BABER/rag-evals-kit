# SPECS — rag-evals-kit

> **ragkit** — a production-RAG starter kit with a **real eval harness**. Pipeline: corpus
> loader -> chunker -> **hybrid retrieval (BM25 + dense, score-fused)** -> **reranker** ->
> **generator with an anti-hallucination grounding gate that abstains** when the retrieved
> context does not support an answer. Everything runs **offline and deterministically** by
> default; real embedders/LLMs are bring-your-own-key.

This document is the contract. The repo is "done" only when every acceptance criterion in §8
passes in CI.

---

## 1. Why this exists (problem)

Most RAG demos retrieve some chunks, stuff them into a prompt, and trust the model. Two things
that actually decide whether a RAG system is usable are routinely skipped:

- **Is retrieval any good?** If the right passage is not in the top-k, no amount of prompting
  saves the answer. This needs **measurement** — recall@k, MRR, nDCG@k against labeled
  relevant chunks — not vibes.
- **Does the system know when to shut up?** The fastest way to lose trust is a confident answer
  to a question the corpus cannot support. A RAG system needs an **abstention** path ("I don't
  know") and a way to **prove** it abstains on the right questions (a negative control).

`ragkit` is a small, transparent starter kit that takes both seriously: every retrieval and
answer metric is a documented pure function with a hand-computed golden test, and the whole
pipeline is graded by a **CI gate** over a labeled QA set that includes questions designed to
be unanswerable.

This is a **generalized, open-source slice** of production retrieval work (a hybrid
semantic+lexical retriever with an LLM reranker and a deterministic no-match safety gate that
refused to hallucinate matches). The private product code, schema, and data are not included;
the corpus and labels shipped here are **synthetic**.

---

## 2. Scope

### In scope (v0.1)
- A **corpus loader** and a deterministic **word-window chunker** with stable chunk ids.
- **Hybrid retrieval**: a correct in-repo **Okapi BM25** (lexical) + an in-memory **dense
  cosine** index (numpy), combined by **Reciprocal Rank Fusion** (default) or a weighted-score
  fuser.
- **Embedders** behind one interface: a deterministic offline **hashing/TF-IDF** embedder (the
  default; what CI uses) and an optional **OpenAI** embedder (BYO key, host-allowlisted).
- A **reranker** stage (deterministic lexical re-scorer by default; a learned cross-encoder is
  roadmap, behind the same interface).
- A **generator** with an **anti-hallucination grounding gate**: a deterministic extractive
  generator that composes an answer from retrieved sentences and **abstains** when the
  IDF-weighted query-term coverage of the context is too low, or the answer is not grounded in
  its cited chunks. An optional **LLM generator** (BYO key) reuses the same gate.
- An **eval harness**: retrieval metrics (recall@k, MRR, nDCG@k), answer **groundedness**, and
  **abstention correctness** over a labeled QA set, with a `ragkit eval` **CI gate** that fails
  on regression.
- A **CLI** (`ragkit query | eval | ingest | metrics | version`) with Rich and JSON output.
- Packaging (src layout, `uv` + `hatchling`, packaged synthetic data), tests, CI, Docker.

### Out of scope (v0.1 — listed so claims stay honest)
- A **learned cross-encoder reranker** (the default reranker is a lexical heuristic in the
  right architectural slot, not a trained model).
- **Persistent / on-disk vector stores** (FAISS, pgvector, Qdrant) and an HNSW ANN index — the
  dense store is brute-force numpy cosine over an in-memory matrix.
- **Heading-aware / semantic chunking** (the chunker is a fixed word-window splitter).
- A **trained or LLM-judged groundedness model**; v0.1's groundedness is a transparent
  token-overlap measure, not a learned NLI faithfulness scorer.
- A served API / UI; v0.1 is a library + CLI.

---

## 3. Domain model

Pure data types (`pydantic`), no I/O:

- **`Document`** — a source doc before chunking: `doc_id`, `title`, `text`, `source`.
- **`Chunk`** — a retrievable unit: `chunk_id` (stable, `{doc_id}#{index}`), `doc_id`, `text`,
  `index`, `title`. `chunk.tokens` exposes the shared tokenizer.
- **`ScoredChunk`** — a `Chunk` plus a `score` and the `stage` that produced it
  (`bm25` | `dense` | `fused` | `rerank`).
- **`Answer`** — the generator's output: `question`, `text`, `status`
  (`answered` | `abstained`), `support_score` (groundedness of the answer), `cited_chunk_ids`.
- **`AnswerStatus`** (enum) — `ANSWERED` or `ABSTAINED` (the anti-hallucination control).
- `tokenize(text)` — the single deterministic tokenizer shared by BM25, grounding, and metrics,
  so all signals are mutually consistent and bit-stable.

---

## 4. Metrics (the defensible core)

All metrics are **pure functions** with no I/O, randomness, or wall-clock, unit-tested against
golden values.

**Retrieval** (over a ranked list of retrieved chunk ids and a gold relevant-id set):

| Metric | Definition |
|---|---|
| **Recall@k** | gold-relevant ids found in the top k ÷ total gold-relevant |
| **Precision@k** | gold-relevant ids in the top k ÷ k |
| **Reciprocal Rank** | 1 / (1-based rank of the first relevant id) |
| **MRR** | mean reciprocal rank over all questions |
| **nDCG@k** | DCG of the top-k (binary relevance, `log2(rank+1)` discount) ÷ ideal DCG |
| **Average Precision** | mean precision@rank at each rank where a relevant id is hit |

**Answer behaviour**:

| Metric | Definition |
|---|---|
| **Groundedness** | fraction of the answer's *content* tokens present in its cited context (1.0 = every substantive token is backed by retrieved text) |
| **Coverage score** | **IDF-weighted** fraction of the question's content terms present in the retrieved context — the **primary abstention gate** (rare, discriminative terms dominate) |
| **Abstention correctness** | share of questions handled correctly: answered when answerable, abstained when unanswerable (the negative control) |

**Gate thresholds (floors set *below* the measured values with margin):**
recall@5 ≥ 0.80, MRR ≥ 0.80, nDCG@5 ≥ 0.80, mean groundedness ≥ 0.90, abstention == 1.00.
The shipped offline run measures recall@5 = 1.000, MRR = 0.952, nDCG@5 = 0.959,
groundedness = 1.000, abstention = 1.000 over 20 questions (14 answerable, 6 unanswerable).

---

## 5. Architecture

```
corpus loader -> chunker -> hybrid retrieval -> reranker -> grounded generator -> Answer
                              (BM25 + dense,      (lexical    (extractive | LLM,
                               RRF / weighted)     rescore)    abstains if unsupported)
                                   |                              |
                              embedder (hashing offline | openai BYO key)
```

- **Layering:** `models` -> `metrics` (pure) -> `chunking` / `embedders` -> `retrieval` ->
  `rerank` -> `generate` -> `pipeline` -> `cli`. Lower layers never import higher ones.
- **Offline-first:** the default stack (hashing embedder + extractive generator) needs no key
  and no network, so the CLI, the tests, the demo, and CI all run reproducibly. Live embedders
  / LLM generation are exercised only when a key is present (opt-in, skipped in CI).
- **Determinism:** the hashing embedder uses a stable hash (`blake2b`, not salted `hash()`),
  and every metric is pure — so given the same corpus and labels, every published number is
  bit-stable.

---

## 6. Interfaces

### CLI
- `ragkit query "<question>" [--corpus FILE] [--fusion rrf|weighted] [--top-k N] [--json]`
- `ragkit eval [--json|--markdown] [--k N]` — runs the harness, prints the scorecard, exits
  non-zero on regression.
- `ragkit ingest [--corpus FILE] [--chunk-size N] [--overlap N]` — chunk a corpus, report the
  chunk count (a dry run of indexing).
- `ragkit metrics` — print the metric glossary (docs-as-code).
- `ragkit version`.

### Library
`from ragkit.pipeline import RagPipeline` — `RagPipeline.from_demo()` /
`RagPipeline.from_corpus(docs)`; `.query(question)` returns retrieved chunks, reranked chunks,
and the (possibly abstaining) `Answer`. Retrieval, fusion, reranking, grounding, and the
metrics are all importable as standalone pure functions.

---

## 7. Security & honesty requirements

- **No secrets in the repo.** Keys come from env / `.env` (gitignored). `.env.example` ships
  placeholders only. A gitleaks job runs in CI.
- **SSRF-aware.** Live embedders/LLM calls go only to a fixed host allowlist
  (`embedders.base.ALLOWED_HOSTS`); no user-supplied URL is fetched at runtime.
- **No fabricated numbers.** Every metric in the README/SPECS is produced by the shipped code
  over the shipped synthetic data and is reproducible with `ragkit eval`. The corpus and labels
  are **synthetic** (a fictional product/company), clearly labeled — not real measurements.
- **Honest groundedness.** v0.1's groundedness is transparent token overlap, not a learned NLI
  faithfulness model; the extractive generator is grounded by construction (it copies from
  context). This is stated, not hidden.
- **License:** MIT.

---

## 8. Acceptance criteria (CI must be green)

1. `uv sync` installs cleanly on Python 3.11 and 3.12.
2. `ruff check` and `ruff format --check` pass.
3. `pytest` passes with **≥85% coverage on the core modules** (CI enforces `--cov-fail-under=90` on the package; achieved: ~98%).
4. **Metric golden tests:** recall@k, MRR, nDCG@k, DCG, AP, RRF, and weighted fusion each have
   a hand-computed expected-value test.
5. **Eval gate:** recall@5 ≥ 0.80, MRR ≥ 0.80, nDCG@5 ≥ 0.80, groundedness ≥ 0.90, abstention
   == 1.00 over the labeled QA set; `ragkit eval` exits 0. CI fails if any drops below.
6. `ragkit query` answers an answerable question and **abstains** on an unanswerable one,
   offline, with no key (CLI smoke test).
7. `uv build` produces a wheel that **includes the data files** (`corpus.json`, `qa.json`), so
   `ragkit` works after `pip install`.
8. README renders a Mermaid pipeline diagram, an **eval results table generated from the
   harness**, and a CI badge.
9. No secret-shaped strings in the tree (gitleaks check in CI).

---

## 9. Roadmap (explicitly NOT in v0.1 — keeps the CV claim honest)

- A **learned cross-encoder reranker** behind the existing `Reranker` protocol.
- **Persistent / ANN vector stores** (FAISS / pgvector / Qdrant, HNSW) behind the dense-index
  interface, for corpora that do not fit in memory.
- **Heading-aware / semantic chunking** and chunk-level metadata filters.
- An **LLM-as-judge groundedness / faithfulness** scorer, validated against human labels with
  the same harness (so the judge itself is gated before it is trusted).
- **More embedders** (sentence-transformers, Cohere, Voyage) behind the `Embedder` protocol.
- A **served API / UI** and a hosted demo.

---

## 10. Verification plan (the "agents that test & verify" step)

Before publish, three independent reviews must pass:
1. **Test/build agent** — fresh `uv sync`, lint, full test + coverage + eval run + wheel build.
2. **Security agent** — adversarial review for SSRF, arbitrary file reads/writes, secret
   leakage, dependency risk.
3. **Honesty/claims agent** — audits every quantitative claim in README/SPECS against what the
   code computes; flags anything not reproducible from the repo.
