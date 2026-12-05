"""Assemble the GitHub Pages site in _site/: the page, plus the results and figures it reads.

Usage:
    python demo/build.py            # then: python -m http.server -d _site 8000
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE_FILES = ["index.html", "style.css", "app.js", "sim.js"]
RESULTS = ["tokenizer_tax.csv", "capacity.csv", "master_table.csv", "h1.txt",
           "h3.txt", "h3_gw_skew.txt"]


def build(out: Path = REPO / "_site") -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    for name in SITE_FILES:
        shutil.copy(REPO / "demo" / name, out / name)
    for name in RESULTS:
        shutil.copy(REPO / "results" / name, out / "data" / name)
    shutil.copytree(REPO / "figures", out / "figures")
    (out / ".nojekyll").touch()  # serve files as they are, no Jekyll processing
    return out


if __name__ == "__main__":
    print(f"built {build()}")
