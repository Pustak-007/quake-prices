"""What could a market period of about 106 days show at all? Computed before looking at it.

    python bench/power.py DATA results/power.json

Uses the days of 2005 to 2015 in place of market days. Two questions:

1. If the market's average price of a strike differs from the true frequency, how large must the
   gap be to be noticed with 80% power at the 5% level (two-sided)?
2. Forecasters A and B differ by a constant factor on the odds of every strike, and A is right.
   How large must the factor be for the log score over the ladder to tell them apart?

Days are not independent, since aftershocks follow large shocks. The spread of means over windows
of the same length shows how much that matters, and is used instead of the formula for
independent days.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from quakeprices import periods
from quakeprices.catalog import day, load, tenths

STRIKES = np.arange(52, 71, 2)  # the exchange's daily ladder, in tenths
DAYS = 106  # 2 September to 16 December 2026
NEEDED = float(norm.ppf(0.975) + norm.ppf(0.8))


def window_error(values: np.ndarray) -> np.ndarray:
    """Standard deviation of the mean over ``DAYS`` days in a row, from all such windows."""
    total = np.cumsum(np.vstack([np.zeros(values.shape[1]), values]), axis=0)
    result: np.ndarray = ((total[DAYS:] - total[:-DAYS]) / DAYS).std(axis=0)
    return result


def main(folder: Path, out: Path) -> None:
    start, end = day("2005-01-01"), periods.TEST_START
    catalog = load(folder)[0].before(end).since(start)
    index = np.floor(catalog.time - start).astype(int)
    largest = np.zeros(int(end - start), np.int64)
    np.maximum.at(largest, index, tenths(catalog.mag))
    hit = (largest[:, None] >= STRIKES).astype(float)
    p = hit.mean(axis=0)
    iid = np.sqrt(p * (1 - p) / DAYS)
    real = window_error(hit)
    error = np.maximum(iid, real)  # never claim more precision than independent days would give

    def score_gap(log_factor: float) -> np.ndarray:
        q = 1 / (1 + (1 - p) / p * np.exp(-log_factor))
        right = hit * np.log(p) + (1 - hit) * np.log(1 - p)
        wrong = hit * np.log(q) + (1 - hit) * np.log(1 - q)
        result: np.ndarray = (right - wrong).sum(axis=1)
        return result

    def strength(log_factor: float) -> float:
        gap = score_gap(log_factor)
        error = max(float(window_error(gap[:, None])[0]), float(gap.std() / np.sqrt(DAYS)))
        return float(gap.mean() / error - NEEDED)

    up, down = brentq(strength, 0.02, 3), brentq(strength, -3, -0.02)
    result = {
        "days": DAYS,
        "source_days": len(largest),
        "strikes": [
            {
                "strike": float(s / 10),
                "frequency": float(p[k]),
                "expected_hits": float(p[k] * DAYS),
                "error_if_independent": float(iid[k]),
                "error_of_windows": float(real[k]),
                "detectable_gap": float(NEEDED * error[k]),
            }
            for k, s in enumerate(STRIKES)
        ],
        "detectable_odds_factor": {"too_high": float(np.exp(up)), "too_low": float(np.exp(down))},
    }
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
