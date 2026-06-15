"""Packaged data: a SYNTHETIC document corpus and a labeled QA set.

The corpus (``corpus.json``) documents a *fictional* product ("Aurora Notes") and company
("Northwind Labs") — it is fabricated for demonstration and testing and describes no real
product, company, or person. The labeled QA set (``qa.json``) provides, for each question,
a gold answer, the gold-relevant chunk ids, and an ``answerable`` flag (some questions are
deliberately unanswerable, to test abstention). Together they exist so the CLI, the tests,
and CI all run deterministically with no network access and no API keys.
"""
