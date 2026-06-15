"""Rendering helpers: Rich tables for a query result and a metric glossary."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from ragkit.pipeline import QueryResult

METRIC_GLOSSARY: dict[str, str] = {
    "recall_at_k": "Fraction of gold-relevant chunks found in the top k retrieved.",
    "mrr": "Mean reciprocal rank: 1 / rank of the first relevant chunk, averaged.",
    "ndcg_at_k": "Rank-discounted gain over the top k, normalized by the ideal ranking.",
    "groundedness": "Fraction of the answer's content tokens supported by the cited context.",
    "abstention_accuracy": (
        "Share of questions handled correctly: answered when answerable, abstained when not."
    ),
    "coverage_score": (
        "IDF-weighted fraction of the question's terms present in the retrieved context "
        "(the primary abstention gate)."
    ),
}


def render_query(result: QueryResult, console: Console | None = None) -> None:
    """Pretty-print a single query's answer plus the chunks it retrieved and reranked."""
    console = console or Console()

    header = Table.grid(padding=(0, 2))
    header.add_row("Question", f"[bold]{result.question}[/bold]")
    status = result.answer.status.value
    colour = "yellow" if result.answer.abstained else "green"
    header.add_row("Status", f"[{colour}]{status}[/{colour}]")
    header.add_row("Support", f"{result.answer.support_score:.2f}")
    console.print(header)
    console.print()

    console.print("[bold]Answer[/bold]")
    console.print(result.answer.text)
    console.print()

    table = Table(title="Reranked context", title_justify="left")
    table.add_column("Chunk", style="cyan", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Cited", justify="center")
    table.add_column("Text", overflow="fold")
    cited = set(result.answer.cited_chunk_ids)
    for sc in result.reranked:
        mark = "*" if sc.chunk_id in cited else ""
        snippet = sc.chunk.text[:120] + ("..." if len(sc.chunk.text) > 120 else "")
        table.add_row(sc.chunk_id, f"{sc.score:.3f}", mark, snippet)
    console.print(table)
