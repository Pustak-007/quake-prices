"""ETAS fits on the years before the test period, and how well they describe them.

    python bench/fit_report.py DATA results/fit.json paper/figures

Part 1 fits several windows that end in 2010 and scores 2011 to 2015 (the choice years). Part 2
refits up to 2016 and looks at the residuals. Nothing from 2016 on is read.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quakeprices import periods
from quakeprices.catalog import Catalog, day, load, tenths
from quakeprices.etas import NAMES, Data, Params, compensator, log_likelihood, rates_at_events
from quakeprices.fit import Fit, fit
from quakeprices.magnitudes import (
    MagnitudeLaw,
    at_least,
    fit_empirical,
    fit_plain,
    fit_tapered,
    histogram,
)
from quakeprices.magnitudes import log_likelihood as law_score
from quakeprices.residuals import residuals

LOW = 5.0
STARTS = (1975, 1980, 1990, 2000, 2005)
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230"


def window(catalog: Catalog, start: float, end: float) -> Data:
    """Events from 1973 excite; those in [start, end) are scored."""
    events = catalog.at_least(LOW).before(end)
    return Data(events.time, tenths(events.mag) / 10 - LOW, start, end)


def poisson(n: int, length: float, rate: float) -> float:
    return n * np.log(rate) - rate * length


def describe(found: Fit) -> dict[str, Any]:
    low, high = found.interval()
    return {
        "events": found.events,
        "log_likelihood": found.log_likelihood,
        "largest_gradient": float(np.abs(found.gradient).max()),
        "at_bound": [NAMES[i] for i in found.at_bound],
        "kernel_error": found.kernel_error,
        "parameters": {
            name: {
                "value": float(found.params.array()[i]),
                "low": float(low.array()[i]),
                "high": float(high.array()[i]),
            }
            for i, name in enumerate(NAMES)
        },
    }


def naive_log_likelihood(params: Params, data: Data) -> float:
    """All pairs, with numpy. For the check and the speed comparison."""
    boost = params.k * np.exp(params.alpha * data.excess)
    total = 0.0
    for i in range(data.first, len(data.time)):
        waits = data.time[i] - data.time[:i]
        past = waits > 0
        total += np.log(params.mu + boost[:i][past] @ (waits[past] + params.c) ** -params.p)
    expected = params.mu * (data.end - data.start)
    late, early = data.end - data.time, np.maximum(data.start - data.time, 0)
    q = 1 - params.p
    expected += boost @ (((late + params.c) ** q - (early + params.c) ** q) / q)
    return float(total - expected)


def choice(catalog: Catalog) -> list[dict[str, Any]]:
    rows = []
    later = window(catalog, periods.CHOICE_START, periods.TEST_START)
    n, length = len(later.time) - later.first, later.end - later.start
    for year in STARTS:
        data = window(catalog, day(f"{year}-01-01"), periods.CHOICE_START)
        found = fit(data)
        rate = found.events / (data.end - data.start)
        score = log_likelihood(found.params, later)[0]
        rows.append(
            {
                "from_year": year,
                **describe(found),
                "choice_events": n,
                "expected_in_choice_years": float(compensator(found.params, later)[1]),
                "score_per_event": score / n,  # this one ranks the variants
                "gain_per_event_over_own_poisson": (score - poisson(n, length, rate)) / n,
                "gain_per_event_over_poisson_with_the_true_mean": (
                    score - poisson(n, length, n / length)
                )
                / n,
            }
        )
    return rows


def law_choice(catalog: Catalog) -> list[dict[str, Any]]:
    """Magnitude laws fitted before the choice years, scored on their magnitudes."""
    events = catalog.at_least(LOW)
    later = histogram(tenths(events.since(periods.CHOICE_START).mag), LOW)
    rows = []
    for year in STARTS:
        past = events.since(day(f"{year}-01-01")).before(periods.CHOICE_START)
        counts = histogram(tenths(past.mag), LOW)
        laws: dict[str, MagnitudeLaw] = {
            "plain": fit_plain(counts, LOW).law,
            "tapered": fit_tapered(counts, LOW).law,
            "empirical": fit_empirical(counts, LOW),
        }
        for name, law in laws.items():
            rows.append(
                {
                    "from_year": year,
                    "law": name,
                    "score_per_event": law_score(law, later) / int(later.sum()),
                    "expected_from_7": float(later.sum() * at_least(law, np.array([7.0]))[0]),
                    "seen_from_7": int(later[20:].sum()),
                }
            )
    return rows


def report(catalog: Catalog, year: int, figures: Path) -> dict[str, Any]:
    data = window(catalog, day(f"{year}-01-01"), periods.TEST_START)
    before = time.perf_counter()
    found = fit(data)
    seconds = time.perf_counter() - before
    path, total = compensator(found.params, data)
    checked = residuals(path, total)
    before = time.perf_counter()
    fast = log_likelihood(found.params, data)[0]
    middle = time.perf_counter()
    slow = naive_log_likelihood(found.params, data)
    after = time.perf_counter()

    times = data.time[data.first :]
    years = list(range(year, 2016))
    edges = np.array([day(f"{y}-01-01") for y in [*years, 2016]])
    seen = np.histogram(times, edges)[0]
    expected = np.diff(
        np.interp(
            edges,
            np.concatenate([[data.start], times, [data.end]]),
            np.concatenate([[0], path, [total]]),
        )
    )
    rate = rates_at_events(found.params, data)
    steps = np.diff(path)
    plot(times, path, steps, years, seen, expected, figures / f"residuals-{year}.png")
    return {
        "from_year": year,
        **describe(found),
        "seconds": seconds,
        "gain_per_event_over_poisson": (
            fast
            - poisson(found.events, data.end - data.start, found.events / (data.end - data.start))
        )
        / found.events,
        "residuals": vars(checked),
        "fast_minus_slow": fast - slow,
        "evaluation_seconds": {"fast": middle - before, "all_pairs": after - middle},
        "share_of_rate_from_background": float(np.mean(found.params.mu / rate)),
        "by_year": [
            {"year": y, "seen": int(s), "expected": float(e)}
            for y, s, e in zip(years, seen, expected, strict=True)
        ],
    }


def plot(
    times: np.ndarray, path: np.ndarray, steps: np.ndarray, years: list[int],
    seen: np.ndarray, expected: np.ndarray, out: Path,
) -> None:  # fmt: skip
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)
    n = len(times)
    axis = axes[0]
    axis.plot(1970 + times / 365.25, np.arange(1, n + 1) - path, color=BLUE, lw=1)
    band = 1.358 * np.sqrt(n)
    axis.axhspan(-band, band, color=GRID, zorder=0)
    axis.set_title("Events counted minus expected", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("year; band: 95% of true models", color=MUTED)
    axis = axes[1]
    ordered = np.sort(steps)
    share = 1 - (np.arange(1, len(ordered) + 1) - 0.5) / len(ordered)
    axis.semilogy(ordered, share, color=BLUE, lw=1.5, label="steps of the fit")
    line = np.linspace(0, -np.log(share[-1]), 50)
    axis.semilogy(line, np.exp(-line), color=ORANGE, lw=1, ls="--", label="true model")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Share of rescaled waits above x", loc="left", color=INK, fontsize=10)
    axis = axes[2]
    axis.plot(years, seen / expected, "o-", color=BLUE, ms=3, lw=1)
    axis.axhline(1, color=ORANGE, lw=1, ls="--")
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    axis.set_title("Events per year over expected", loc="left", color=INK, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)


def main(folder: Path, out: Path, figures: Path) -> None:
    catalog = load(folder)[0].before(periods.TEST_START)
    starts, laws = choice(catalog), law_choice(catalog)
    start = max(starts, key=lambda row: row["score_per_event"])
    law = max(laws, key=lambda row: row["score_per_event"])
    result = {
        "threshold": LOW,
        "chosen": {
            "start": start["from_year"],
            "law": law["law"],
            "law_start": law["from_year"],
        },
        "choice": starts,
        "law_choice": laws,
        "final": [report(catalog, year, figures) for year in (1980, 1990, 2000)],
    }
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
