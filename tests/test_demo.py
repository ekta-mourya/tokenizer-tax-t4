"""The GitHub Pages demo builds from the committed results, and its simulator matches the measurements."""
import csv
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def load_build_module():
    spec = importlib.util.spec_from_file_location("demo_build", REPO / "demo" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_has_everything_the_page_loads(tmp_path):
    out = load_build_module().build(tmp_path / "_site")
    page = (out / "index.html").read_text()
    app = (out / "app.js").read_text()
    for name in ["style.css", "app.js", "sim.js", ".nojekyll"]:
        assert (out / name).exists(), name
    assert "app.js" in page and "style.css" in page
    for data_file in ["tokenizer_tax.csv", "capacity.csv", "master_table.csv", "h1.txt",
                      "h3.txt", "h3_gw_skew.txt"]:
        assert f'load("{data_file}")' in app
        assert (out / "data" / data_file).exists(), data_file
    for figure in (REPO / "figures").glob("*.png"):
        assert figure.name in page + app, f"{figure.name} is not shown on the page"
        assert (out / "figures" / figure.name).exists()


@pytest.fixture(scope="module")
def simulated():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    with open(REPO / "results" / "tokenizer_tax.csv", newline="") as table:
        ratios = {row["lang"]: float(row["ratio_total"]) for row in csv.DictReader(table)}
    output = subprocess.run([node, str(REPO / "tests" / "check_simulation.mjs"), json.dumps(ratios)],
                            check=True, capture_output=True, text=True, cwd=REPO).stdout
    return json.loads(output)


def test_simulated_token_vtc_is_unfair_in_both_workloads(simulated):
    assert simulated["equal/token-vtc"]["jain"] < 0.6
    assert simulated["skew/token-vtc"]["jain"] < 0.6


def test_simulated_content_vtc_is_fairest_in_both_workloads(simulated):
    for workload in ["equal", "skew"]:
        fairest = max(["fcfs", "token-vtc", "content-vtc"], key=lambda p: simulated[f"{workload}/{p}"]["jain"])
        assert fairest == "content-vtc"
        assert simulated[f"{workload}/content-vtc"]["jain"] > 0.95


def test_simulated_fairness_costs_throughput_when_english_dominates(simulated):
    assert simulated["skew/content-vtc"]["total"] < 0.7 * simulated["skew/fcfs"]["total"]
