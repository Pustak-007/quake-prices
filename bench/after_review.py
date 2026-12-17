"""Checks that were asked for after the results were known. None of them changes a choice.

    python bench/after_review.py DATA/usgs results/after_review.json

1. Brier scores by strike, and the gain by recent shocks, also against B3. The rule compares by
   strike with B2 only, which turned out to be the weaker opponent.
2. The other start years of the fit, scored on the test years. The rule promised them as a check.
3. Other ways of counting past days. Is B3 easy to beat because its window was badly chosen?
4. Does the range for a yearly count contain the count in simulated years of the model? And how
   much wider is a range that is stated at the start of the year?
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from part_a import BLOCK, DRAWS, largest_recent, run

from quakeprices import periods
from quakeprices.catalog import day, load, tenths
from quakeprices.daily import LAW_START, LOW, STRIKES, Model, etas, fit_before, shares
from quakeprices.etas import Data
from quakeprices.fit import fit
from quakeprices.forecast import bins, solve, states
from quakeprices.magnitudes import fit_empirical, histogram
from quakeprices.score import classes, daily_largest, log_score, mean_interval, outcome
from quakeprices.simulate import simulate

STARTS = (1975, 1980, 1990, 2000, 2005)
WINDOWS = (730, 1825, 3650)
YEARS = 300
SIZE = 8192


def rolling_shares(largest: np.ndarray, days: int, window: int) -> np.ndarray:
    """For each of the last ``days`` days, the share of the ``window`` days before it."""
    return np.array(
        [shares(largest[i - window : i]) for i in range(len(largest) - days, len(largest))]
    )


def simulated_years(model: Model, time: np.ndarray, tenth: np.ndarray) -> dict[str, Any]:
    """Years drawn from the model itself, from 1 January 2016 on, judged like the real ones."""
    start, rng = periods.TEST_START, np.random.default_rng(0)
    past = time < start
    history = time[past], tenth[past]
    moments = start + np.arange(365)
    half = np.arange(SIZE // 2 + 1)
    z = np.repeat(np.exp(-2j * np.pi * half / SIZE)[:, None], len(bins(model.law)[0]), axis=1)
    window = solve(model.params, model.law, 1.0, z)
    counts, inside = [], 0
    for _ in range(YEARS):
        t, m = simulate(model.params, model.law, start, start + 365, rng, history)
        full = np.append(history[0], t), np.append(history[1], m)
        state = states(model.params, full[0], full[1] / 10 - LOW, moments).sum(axis=0)
        total = np.cumsum(np.fft.irfft(np.exp(window.log_none(state, 365)), SIZE))
        low, high = np.searchsorted(total, [0.025, 0.975])
        counts.append(len(t))
        inside += int(low <= len(t) <= high)
    low, high = np.quantile(counts, [0.025, 0.975])
    return {
        "years": YEARS,
        "coverage": inside / YEARS,
        "range_at_the_start_of_the_year": [float(low), float(high)],
    }


def main(folder: Path, out: Path) -> None:
    result = run(folder, periods.TEST_START, periods.MARKET_START, refit=True)
    series = result["_series"]
    moments, hit, none = series["moments"], series["hit"], series["none"]
    catalog = load(folder)[0].at_least(LOW).before(periods.MARKET_START)
    time, tenth = catalog.time, tenths(catalog.mag)
    happened = outcome(daily_largest(time, tenth, moments[0], len(moments)), STRIKES)

    def score(p: np.ndarray) -> np.ndarray:
        return log_score(classes(p), happened)

    ours = score(none["etas"])
    past = largest_recent(time, tenth, moments)
    gain = ours - score(none["B3"])
    brier = {k: (1 - none[k] - hit) ** 2 for k in ("etas", "B3")}

    law = fit_empirical(
        histogram(tenth[(time >= LAW_START) & (time < periods.TEST_START)], LOW), LOW
    )
    starts = []
    for year in STARTS:
        before = time < periods.TEST_START
        data = Data(
            time[before], tenth[before] / 10 - LOW, day(f"{year}-01-01"), periods.TEST_START
        )
        found = fit(data)
        ahead = score(etas(Model(found.params, law, 0.0, found), time, tenth, moments))
        starts.append(
            {
                "start": year,
                "minus_B2": float((ahead - score(none["B2"])).mean()),
                "minus_B3": float((ahead - score(none["B3"])).mean()),
            }
        )

    longest = max(WINDOWS)
    days = daily_largest(time, tenth, moments[0] - longest, longest + len(moments))
    others = []
    for window in WINDOWS:
        other = score(rolling_shares(days, len(moments), window))
        others.append({"window": window, "gain": asdict(mean_interval(ours - other, BLOCK, DRAWS))})

    output = {
        "brier_etas_minus_B3": [
            {
                "strike": float(s / 10),
                **asdict(mean_interval(brier["etas"][:, k] - brier["B3"][:, k], BLOCK, DRAWS)),
            }
            for k, s in enumerate(STRIKES)
        ],
        "gain_over_B3_by_recent_shock": [
            {
                "largest_of_last_7_days": name,
                "share_of_days": float(mask.mean()),
                "gain": float(gain[mask].mean()),
                "share_of_total_gain": float(gain[mask].sum() / gain.sum()),
            }
            for name, mask in (
                ("below 7.0", past < 70),
                ("7.0 to 7.7", (past >= 70) & (past < 78)),
                ("7.8 or more", past >= 78),
            )
        ],
        "start_years": starts,
        "rolling_shares": others,
        "simulated_years": simulated_years(
            fit_before(time, tenth, periods.TEST_START), time, tenth
        ),
    }
    out.write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
