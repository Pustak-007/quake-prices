"""Runs every experiment in order and writes results/*.json and the figures.

    python bench/reproduce.py DATA 2026-12-17

DATA holds the folders ``usgs`` and ``kalshi`` written by the two fetch commands; the date is the
name of the listing folder. The recovery study takes most of the time.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"


def run(script: str, *args: object) -> None:
    print(script, flush=True)
    subprocess.run([sys.executable, HERE / script, *map(str, args)], check=True)


if __name__ == "__main__":
    data, day = Path(sys.argv[1]), sys.argv[2]
    run("check_download.py", data / "kalshi", day, OUT / "download.json")
    run("catalog_report.py", data / "usgs", OUT / "catalog.json")
    run("power.py", data / "usgs", OUT / "power.json")
    run("recovery.py", OUT / "recovery.json")
    run("fit_report.py", data / "usgs", OUT / "fit.json", HERE.parent / "paper" / "figures")
    run("forecast_check.py", data / "usgs", OUT / "forecast_check.json")
    run("bootstrap_coverage.py", OUT / "bootstrap_coverage.json")
    figures = HERE.parent / "paper" / "figures"
    run("part_a.py", data / "usgs", OUT / "choice_years.json", figures, "choice")
    run("part_a.py", data / "usgs", OUT / "part_a.json", figures, "test")
    versions = data / "versions"
    run("revisions.py", data / "usgs", versions, OUT / "revisions.json", figures / "revisions.png")
    run("cat_bond.py", data / "usgs", OUT / "cat_bond.json")
    run("mutations.py", OUT / "mutations.json")
