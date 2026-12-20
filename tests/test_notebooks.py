"""Validate nbformat structure and subprocess UTF-8 hygiene in notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat


def test_analysis_notebook_valid_and_reads_only_results() -> None:
    path = Path("notebooks/analysis.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "RESULTS_DIR" in full_src
    assert "pairs_results.json" in full_src


def test_colab_notebook_valid_and_uses_utf8_subprocess() -> None:
    path = Path("notebooks/run_colab.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "PYTHONUTF8" in full_src
    assert 'encoding="utf-8"' in full_src
    assert 'errors="replace"' in full_src
