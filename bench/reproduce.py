"""Runs every experiment in order and writes results/*.json, the figures and the paper's numbers.

    python bench/reproduce.py DATA

DATA holds the folders ``usgs``, ``versions`` and ``kalshi`` written by the fetch commands. The
recovery study and the planted errors take most of the time.
"""

import subprocess
import sys
from pathlib import Path

from quakeprices.market import LISTED

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"


def run(script: str, *args: object) -> None:
    print(script, flush=True)
    subprocess.run([sys.executable, ROOT / script, *map(str, args)], check=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    usgs, versions, market = data / "usgs", data / "versions", data / "kalshi"
    run("bench/catalog_report.py", usgs, OUT / "catalog.json")
    run("bench/power.py", usgs, OUT / "power.json")
    run("bench/recovery.py", OUT / "recovery.json")
    run("bench/fit_report.py", usgs, OUT / "fit.json", FIGURES)
    run("bench/forecast_check.py", usgs, OUT / "forecast_check.json")
    run("bench/bootstrap_coverage.py", OUT / "bootstrap_coverage.json")
    run("bench/part_a.py", usgs, OUT / "choice_years.json", FIGURES, "choice")
    run("bench/part_a.py", usgs, OUT / "part_a.json", FIGURES, "test")
    run("bench/after_review.py", usgs, OUT / "after_review.json")
    run("bench/revisions.py", usgs, versions, OUT / "revisions.json", FIGURES / "revisions.png")
    run("bench/cat_bond.py", usgs, OUT / "cat_bond.json")
    run("bench/check_download.py", market, LISTED, OUT / "download.json")
    run("bench/part_b.py", market, usgs, versions, OUT / "part_b.json", FIGURES)
    run("bench/mutations.py", OUT / "mutations.json")
    run("paper/make.py")
