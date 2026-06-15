"""ragkit command-line interface (Typer + Rich)."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from ragkit import __version__

# Ensure Unicode (Rich box-drawing) survives a non-UTF-8 Windows console / pipe.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            _reconfigure(encoding="utf-8")

app = typer.Typer(
    add_completion=False,
    help="Production-RAG starter kit: hybrid retrieval + reranking + grounded generation + evals.",
    no_args_is_help=True,
)
console = Console()
err = Console(stderr=True)


def _build_pipeline(corpus: Path | None, fusion: str):
    from ragkit.pipeline import RagPipeline, load_corpus

    documents = load_corpus(corpus) if corpus else load_corpus()
    return RagPipeline.from_corpus(documents, fusion=fusion)


@app.command()
def query(
    question: str = typer.Argument(..., help="The question to answer over the corpus."),
    corpus: Path | None = typer.Option(None, help="Custom corpus JSON. Omit for the demo corpus."),
    fusion: str = typer.Option("rrf", help="Fusion strategy: rrf | weighted."),
    top_k: int = typer.Option(4, min=1, max=20, help="Chunks kept after reranking."),
    as_json: bool = typer.Option(False, "--json", help="Emit the result as JSON."),
) -> None:
    """Answer a question with the offline RAG pipeline (abstains if unsupported)."""
    pipeline = _build_pipeline(corpus, fusion)
    result = pipeline.query(question, top_k=top_k)
    if as_json:
        payload = {
            "question": result.question,
            "answer": result.answer.model_dump(),
            "reranked": [
                {"chunk_id": s.chunk_id, "score": round(s.score, 4)} for s in result.reranked
            ],
        }
        console.print_json(json.dumps(payload))
    else:
        from ragkit.report import render_query

        render_query(result, console)


@app.command()
def ingest(
    corpus: Path | None = typer.Option(None, help="Custom corpus JSON. Omit for the demo corpus."),
    chunk_size: int = typer.Option(60, min=1, help="Chunk size in words."),
    overlap: int = typer.Option(15, min=0, help="Chunk overlap in words."),
) -> None:
    """Chunk a corpus and report the resulting chunk count (a dry run of indexing)."""
    from ragkit.chunking import chunk_corpus
    from ragkit.pipeline import load_corpus

    documents = load_corpus(corpus) if corpus else load_corpus()
    chunks = chunk_corpus(documents, chunk_size=chunk_size, overlap=overlap)
    console.print(
        f"Ingested [bold]{len(documents)}[/bold] documents into "
        f"[bold]{len(chunks)}[/bold] chunks "
        f"(size={chunk_size}, overlap={overlap})."
    )


@app.command()
def eval(  # noqa: A001 - "eval" is the natural subcommand name
    markdown: bool = typer.Option(False, "--markdown", help="Emit the scorecard as Markdown."),
    as_json: bool = typer.Option(False, "--json", help="Emit the scorecard as JSON."),
    k: int = typer.Option(5, min=1, help="Cutoff k for recall@k / nDCG@k."),
) -> None:
    """Grade the pipeline against the labeled QA set; exit non-zero if below the gate."""
    from ragkit.evals import format_markdown, run_eval

    result = run_eval(k=k)
    if markdown:
        console.print(format_markdown(result))
    elif as_json:
        console.print_json(json.dumps(result.to_dict()))
    else:
        status = "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
        console.print(f"RAG eval: {status}")
        console.print(
            f"  recall@{result.k}={result.recall_at_k:.3f}  MRR={result.mrr:.3f}  "
            f"nDCG@{result.k}={result.ndcg_at_k:.3f}"
        )
        console.print(
            f"  groundedness={result.mean_groundedness:.3f}  "
            f"abstention={result.abstention_accuracy:.3f} "
            f"(answered {result.answerable_answered}/{result.n_answerable} answerable, "
            f"abstained {result.unanswerable_abstained}/{result.n_unanswerable} unanswerable)"
        )
        if result.errors:
            console.print(f"  errors: {', '.join(result.errors)}")
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def metrics() -> None:
    """Print the metric glossary (definition of every eval metric)."""
    from ragkit.report import METRIC_GLOSSARY

    for name, definition in METRIC_GLOSSARY.items():
        console.print(f"[bold cyan]{name}[/bold cyan]: {definition}")


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(__version__)


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(app())
