from __future__ import annotations

import json

from typer.testing import CliRunner

from ragkit.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_query_answerable():
    result = runner.invoke(app, ["query", "How are passwords stored by Northwind Labs?"])
    assert result.exit_code == 0
    assert "salted hashes" in result.stdout
    assert "answered" in result.stdout


def test_query_unanswerable_abstains():
    result = runner.invoke(app, ["query", "What is the price of the Enterprise plan?"])
    assert result.exit_code == 0
    assert "abstained" in result.stdout
    assert "I don't know" in result.stdout


def test_query_json():
    result = runner.invoke(app, ["query", "Which export formats are supported?", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["question"]
    assert "answer" in payload and "status" in payload["answer"]


def test_ingest():
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 0
    assert "documents into" in result.stdout
    assert "chunks" in result.stdout


def test_eval_passes_and_exits_zero():
    result = runner.invoke(app, ["eval"])
    assert result.exit_code == 0
    assert "PASS" in result.stdout


def test_eval_json():
    result = runner.invoke(app, ["eval", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["passed"] is True


def test_eval_markdown():
    result = runner.invoke(app, ["eval", "--markdown"])
    assert result.exit_code == 0
    assert "RAG eval" in result.stdout


def test_metrics_glossary():
    result = runner.invoke(app, ["metrics"])
    assert result.exit_code == 0
    assert "recall_at_k" in result.stdout
