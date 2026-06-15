# rag-evals-kit

[![ci](https://github.com/ar-baber/rag-evals-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/ar-baber/rag-evals-kit/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A production-RAG starter kit with a _real_ eval harness: hybrid retrieval (BM25 + dense, score-fused) -> reranking -> a generator with an anti-hallucination grounding gate that abstains ("I don't know") when the retrieved context doesn't support an answer — graded by a CI gate over a labeled QA set.**

Most RAG demos retrieve some chunks, stuff them in a prompt, and trust the model. `ragkit`
takes seriously the two things that actually decide whether a RAG system is usable:

1. **Is retrieval any good?** Measured with **recall@k, MRR, nDCG@k** against labeled relevant
   chunks — not vibes.
2. **Does it know when to shut up?** A confident answer to a question the corpus can't support
   is the fastest way to lose trust. `ragkit` has an **abstention** path and a **negative
   control** that proves it abstains on the right questions.

> **Runs in one command with no API key.** The default stack (a deterministic hashing/TF-IDF
> embedder + an extractive generator) is fully offline and reproducible, so the demo, the
> tests, and CI all run with no network and no keys. Swap in the BYO-key OpenAI embedder/LLM
> when you want live quality.

This is a generalized, open-source slice of production retrieval work (a hybrid semantic+lexical
retriever with an LLM reranker and a deterministic no-match safety gate that refused to
hallucinate matches). The private product code, schema, and data are not included; the bundled
corpus and labels are **synthetic**.

---

## Quickstart

```bash
# 1. clone, then (uses uv: https://docs.astral.sh/uv/)
uv sync --extra dev

# 2. ask a question over the synthetic demo corpus (offline, deterministic)
uv run ragkit query "How are passwords stored by Northwind Labs?"

# 3. ask something the corpus can't answer -> it abstains instead of hallucinating
uv run ragkit query "What is the price of the Enterprise plan?"

# 4. grade the whole pipeline against the labeled QA set (the CI gate)
uv run ragkit eval
```

Bring your own key for live embeddings / generation:

```bash
export OPENAI_API_KEY=sk-...
# the openai embedder/generator are drop-in replacements behind the same interfaces
```

---

## Sample output (offline demo)

```
Question  How are passwords stored by Northwind Labs?
Status    answered
Support   1.00

Answer
Passwords are stored only as salted hashes using a memory hard hashing function, never as plain text.

Reranked context
  security#0  0.74  *  Northwind Labs protects Aurora Notes accounts with several layers...
  ...
```

```
Question  What is the price of the Enterprise plan?
Status    abstained
Support   0.00

Answer
I don't know based on the provided context.
```

The corpus describes Free, Pro, and Team plans only — there is no Enterprise plan, so the
grounding gate abstains rather than inventing a price.

---

## How it works

```mermaid
flowchart LR
    Corpus["Corpus loader<br/>(synthetic docs)"] --> Chunker["Chunker<br/>(word windows,<br/>stable ids)"]
    Chunker --> Chunks["Chunks"]
    subgraph retrieval["Hybrid retrieval"]
        BM25["BM25<br/>(lexical)"]
        Dense["Dense cosine<br/>(numpy)"]
        Fuse["Fusion<br/>(RRF / weighted)"]
        BM25 --> Fuse
        Dense --> Fuse
    end
    Chunks --> retrieval
    Embedder["Embedder<br/>hashing (offline) ·<br/>openai (BYO key)"] -.-> Dense
    Fuse --> Rerank["Reranker<br/>(lexical rescore)"]
    Rerank --> Gen["Generator<br/>+ grounding gate"]
    Gen -->|supported| Ans["Answer<br/>(grounded, cited)"]
    Gen -->|unsupported| Abstain["Abstain<br/>(I don't know)"]
    Labels["labeled QA set<br/>(answerable + unanswerable)"] -.grades.-> retrieval
    Labels -.grades.-> Gen
```

Layering is strict (`models -> metrics -> chunking/embedders -> retrieval -> rerank -> generate
-> pipeline -> cli`); lower layers never import higher ones. Every metric is a pure function
with no I/O, randomness, or wall-clock — so results are bit-stable and each has a hand-computed
golden test. The offline embedder uses a stable hash (`blake2b`, not Python's salted `hash()`),
so embeddings are identical across runs and machines.

### The grounding gate (anti-hallucination)

The generator abstains in two cases:

- **Coverage gate (primary).** It's not enough that the question shares words with the corpus —
  almost everything mentions the product name. Coverage is weighted by **inverse document
  frequency**, so the rare, *discriminative* query terms ("Enterprise", "Slack", "passwords")
  must actually be present in the retrieved context. If the IDF-weighted coverage is below the
  floor, the question is treated as unanswerable from this corpus.
- **Groundedness gate (secondary).** The drafted answer's content tokens must be supported by
  its cited chunks. The extractive generator copies from context (grounded by construction);
  the same gate also guards the optional **LLM generator**, overriding an ungrounded model
  answer with abstention.

---

## Evals — retrieval and grounding are measured, not assumed

The pipeline is graded against a **synthetic labeled QA set** ([`evals/qa.json`](evals/qa.json))
on every CI run. It has 20 questions: 14 answerable (with gold answers and gold relevant chunk
ids) and 6 deliberately **unanswerable** (negative controls — the system must abstain). The
gate (SPECS §4/§8): **recall@5 ≥ 0.80, MRR ≥ 0.80, nDCG@5 ≥ 0.80, groundedness ≥ 0.90,
abstention == 1.00**, else `ragkit eval` exits non-zero and CI fails. Thresholds are floors set
*below* the measured values.

<!-- generated by `ragkit eval --markdown`; do not edit by hand -->
**RAG eval - PASS** (gate: recall@5 >= 0.8, MRR >= 0.8, nDCG@5 >= 0.8, groundedness >= 0.9, abstention == 1.0)

| Metric | Value |
|---|---|
| Questions (14 answerable, 6 unanswerable) | 20 |
| Recall@5 (answerable) | 1.000 |
| **MRR** | **0.952** |
| **nDCG@5** | **0.959** |
| Mean groundedness (answered) | 1.000 |
| **Abstention correctness** | **1.000** |
| - answerable answered | 14/14 |
| - unanswerable abstained | 6/6 |

Reproduce with `uv run ragkit eval --markdown`. MRR is below 1.0 honestly: for a few questions
the first gold-relevant chunk is not at rank 1 of the fused list. Groundedness is 1.0 by
construction for the extractive generator (it copies from context) — the metric is most useful
when grading the optional LLM generator, which can drift. All numbers come from the shipped
offline code over the shipped synthetic data.

### Metrics

Retrieval: `recall@k`, `precision@k`, `MRR`, `nDCG@k`, `average precision`. Answer:
`groundedness` (answer support by cited context), `coverage` (IDF-weighted, the abstention
gate), `abstention correctness`. Definitions: `ragkit metrics` or [SPECS.md §4](SPECS.md).

---

## Use it as a library

```python
from ragkit.pipeline import RagPipeline

pipe = RagPipeline.from_demo()                 # or RagPipeline.from_corpus(my_documents)
result = pipe.query("Which export formats does Aurora Notes support?")

print(result.answer.status.value)              # "answered" | "abstained"
print(result.answer.text)                      # the grounded answer (or "I don't know ...")
print([c.chunk_id for c in result.reranked])   # the cited context
```

Retrieval, fusion, reranking, grounding, and every metric are also importable as standalone
pure functions (`ragkit.retrieval`, `ragkit.rerank`, `ragkit.generate`, `ragkit.metrics`).

---

## Run your own demo

```bash
docker build -t ragkit .
docker run --rm ragkit                 # runs the offline eval gate
docker run --rm ragkit query "How does sync handle offline edits?"
```

---

## Project layout

```
src/ragkit/
  models.py        # pydantic domain model + the shared tokenizer
  chunking.py      # word-window chunker (stable chunk ids)
  embedders/       # hashing (offline, default) + openai (BYO key, allowlisted)
  retrieval.py     # BM25 + dense cosine + RRF / weighted fusion
  rerank.py        # deterministic lexical reranker (Reranker protocol)
  generate.py      # extractive generator + the anti-hallucination grounding gate
  generate_llm.py  # optional LLM generator (BYO key), same gate
  metrics.py       # recall@k / MRR / nDCG@k / groundedness (pure, golden-tested)
  evals.py         # the harness + CI gate
  pipeline.py      # corpus -> chunk -> retrieve -> rerank -> generate
  cli.py           # Typer CLI
  report.py        # Rich rendering + glossary
  data/            # SYNTHETIC corpus + labeled QA set (packaged)
evals/qa.json      # labeled QA set (repo copy)
tests/             # pytest, ~98% coverage on core modules, golden metric tests
SPECS.md           # the build contract
docs/ADR.md        # architecture decisions
```

---

## Honesty notes

- The corpus (`src/ragkit/data/corpus.json`) and labels (`evals/qa.json`) are **synthetic** —
  a fictional product ("Aurora Notes") and company ("Northwind Labs"). They describe no real
  product, company, or person. They exist so every published number is reproducible offline.
- The default embedder is **lexical** (feature-hashing TF-IDF), not semantic — it has no synonym
  understanding. The BYO-key OpenAI embedder is a drop-in for real semantic retrieval.
- **Groundedness** is transparent token overlap, not a learned NLI faithfulness model; the
  extractive generator is grounded by construction. This is stated, not implied.
- The reranker is a **deterministic lexical heuristic** in the right architectural slot, not a
  trained cross-encoder. **Out of scope** for v0.1 (documented in [SPECS §9](SPECS.md#9-roadmap-explicitly-not-in-v01--keeps-the-cv-claim-honest)):
  a learned cross-encoder, persistent/ANN vector stores, heading-aware chunking, an LLM-judge
  groundedness scorer, a served API/UI.

---

## Author

**Abdul Rehman Baber** — AI Engineer (production RAG, retrieval, agents & evals).
GitHub: [@ar-baber](https://github.com/ar-baber) · License: [MIT](LICENSE)
