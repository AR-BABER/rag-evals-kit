# Contributing to rag-evals-kit

Thanks for your interest! This is a small, focused starter kit — contributions that keep it
that way are very welcome.

## Setup

```bash
uv sync --extra dev
uv run pytest          # the test suite
uv run ruff check .    # lint
uv run ruff format .   # format
uv run ragkit eval     # the RAG eval quality gate
```

## The bar (same as CI)

A change is mergeable when:

1. `ruff check .` and `ruff format --check .` pass.
2. `pytest` passes with ≥85% coverage on the core modules (we run `--cov=ragkit`, ~98%).
3. Every new metric has a hand-computed golden test.
4. `ragkit eval` passes the gate (recall@5 ≥ 0.80, MRR ≥ 0.80, nDCG@5 ≥ 0.80,
   groundedness ≥ 0.90, abstention == 1.00). If you change the corpus or labels, update
   `evals/qa.json` *and* the packaged copy (`src/ragkit/data/qa.json`) together — a test
   enforces they match — and re-run `ragkit eval --markdown` to refresh the README table.
5. No secrets in the tree.

## Good first contributions

- A new **embedder** (implement the `Embedder` protocol; add any host to `ALLOWED_HOSTS`; keep
  it BYO-key and out of CI).
- A new **reranker** (implement the `Reranker` protocol — a learned cross-encoder is the
  flagship roadmap item).
- A new **metric** (pure function in `metrics.py` + golden test + glossary entry).
- Expanding the **eval set** (`evals/qa.json`) with more labeled questions, especially more
  unanswerable negative controls.
- A **persistent / ANN vector store** behind the `DenseIndex` interface (see SPECS §9).

## Design rules

- Keep the layering strict: `models -> metrics -> chunking/embedders -> retrieval -> rerank ->
  generate -> pipeline -> cli`.
- Metrics stay pure: no I/O, no randomness, no wall-clock.
- The offline default stack must stay deterministic and key-free.
- Don't add a number to the README that the code can't reproduce over the shipped data.
- ASCII-only in CLI stdout (Windows-safe); Unicode is fine inside Markdown files.
