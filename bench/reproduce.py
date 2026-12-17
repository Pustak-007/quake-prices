"""Runs every experiment in order and writes results/*.json and the figures.

    python bench/reproduce.py DATA 2026-12-17

DATA holds the folders ``usgs`` and ``kalshi`` written by the two fetch commands; the date is the
name of the listing folder. Takes about fifteen minutes on an Apple M3, most of it for the recovery study.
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
    run("mutations.py", OUT / "mutations.json")
