"""The committed results must be exactly what the committed data and code produce."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TABLES = ["capacity.csv", "h1.txt", "h2.txt", "master_table.csv", "h3.txt", "h3_gw_skew.txt",
          "gateway_table.csv", "gateway_table_gw_skew.csv"]


def run(script: str, *args: str, results: Path, figures: Path) -> None:
    subprocess.run([sys.executable, str(REPO / script), "--results", str(results), "--figures", str(figures), *args],
                   check=True, capture_output=True, cwd=REPO)


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory) -> Path:
    committed = REPO / "results"
    assert (committed / "summary_windowed.csv").exists(), (
        "results/summary_windowed.csv is missing: without it (or results/runs/) the analysis "
        "cannot reproduce the committed tables")
    results = tmp_path_factory.mktemp("results")
    figures = tmp_path_factory.mktemp("figures")
    for name in ["summary.csv", "summary_windowed.csv", "tokenizer_tax.csv", "kv.json"]:
        shutil.copy(committed / name, results / name)
    run("analyze.py", results=results, figures=figures)
    run("analyze_gateway.py", "--tag", "gw", results=results, figures=figures)
    run("analyze_gateway.py", "--tag", "gw-skew", results=results, figures=figures)
    return results


@pytest.mark.parametrize("table", TABLES)
def test_committed_table_matches_a_fresh_analysis(regenerated, table):
    assert (regenerated / table).read_text() == (REPO / "results" / table).read_text()
