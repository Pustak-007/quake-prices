"""Do the bootstrap intervals cover the truth as often as they say?

    python bench/bootstrap_coverage.py results/bootstrap_coverage.json

Series with a known mean of zero, as long as the two periods of the study and with their mean block
lengths. Neighbouring days are correlated (AR(1)), and the shocks are normal or strongly skewed, as
score differences are. The share of 95% intervals that contain zero should be 0.95.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from quakeprices.score import mean_interval

SERIES = 1000
DRAWS = 600
CASES = ((3897, 30.0), (106, 7.0))  # days, mean block


def one(job: tuple[int, float, float, bool]) -> dict[str, object]:
    days, block, link, skewed = job
    rng = np.random.default_rng([days, int(link * 100), skewed])
    covered = above = 0
    for i in range(SERIES):
        shocks = rng.exponential(size=days + 100) - 1 if skewed else rng.normal(size=days + 100)
        series = lfilter([1.0], [1.0, -link], shocks)[100:]
        got = mean_interval(series, block, DRAWS, seed=i)
        covered += got.low <= 0 <= got.high
        above += got.low > 0
    return {
        "days": days,
        "mean_block": block,
        "correlation": link,
        "skewed": skewed,
        "coverage": covered / SERIES,
        "wrongly_positive": above / SERIES,
    }


def main(out: Path) -> None:
    jobs = [(d, b, r, s) for (d, b), r, s in product(CASES, (0.0, 0.3, 0.6, 0.8), (False, True))]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    out.write_text(json.dumps({"series": SERIES, "draws": DRAWS, "cases": rows}, indent=1) + "\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
