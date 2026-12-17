"""Part A of docs/evaluation-rule.md: daily forecasts against the catalogue.

    python bench/part_a.py DATA results/choice_years.json paper/figures choice
    python bench/part_a.py DATA results/part_a.json paper/figures test

``choice`` runs the same code on 2011 to 2015 with models fitted to 2010. It was used to find errors
before ``test`` was run.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quakeprices import periods
from quakeprices.catalog import DAY, day, load, tenths
from quakeprices.daily import (
    LOW,
    STRIKES,
    Model,
    count_chances,
    etas,
    fit_before,
    poisson,
    recent_rate,
    shares,
)
from quakeprices.etas import NAMES
from quakeprices.score import (
    classes,
    daily_largest,
    log_score,
    mean_interval,
    outcome,
    reliability,
)

BLOCK = 30.0
DRAWS = 10_000
PAST_DAYS = 3650  # of the baseline that counts days
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230"


def year_of(moment: float) -> int:
    return datetime.fromtimestamp(moment * DAY, UTC).year


def run(folder: Path, first: float, end: float, refit: bool) -> dict[str, Any]:
    """Forecasts and scores for the days in [first, end). ``refit``: every 1 January."""
    catalog = load(folder)[0].at_least(LOW).before(end)
    time, tenth = catalog.time, tenths(catalog.mag)
    moments = np.arange(first, end)
    years = np.array([year_of(m) for m in moments])
    none = {k: np.empty((len(moments), len(STRIKES))) for k in ("etas", "B1", "B2", "B3", "frozen")}
    frozen = fit_before(time, tenth, first)
    none["frozen"] = etas(frozen, time, tenth, moments)
    models: dict[int, Model] = {}
    counts = []
    for year in np.unique(years):
        mine = years == year
        start = day(f"{year}-01-01")
        model = fit_before(time, tenth, start) if refit else frozen
        models[int(year)] = model
        none["etas"][mine] = etas(model, time, tenth, moments[mine])
        none["B1"][mine] = poisson(model, np.full(mine.sum(), model.rate))
        none["B2"][mine] = poisson(model, recent_rate(time, moments[mine]))
        before = daily_largest(time, tenth, start - PAST_DAYS, PAST_DAYS)
        none["B3"][mine] = shares(before)
        chances = count_chances(model, time, tenth, moments[mine], 8192)
        seen = int(np.sum((time >= moments[mine][0]) & (time < moments[mine][-1] + 1)))
        total = np.cumsum(chances)
        counts.append(
            {
                "year": int(year),
                "days": int(mine.sum()),
                "seen": seen,
                "expected": float(chances @ np.arange(len(chances))),
                "low": int(np.searchsorted(total, 0.025)),
                "high": int(np.searchsorted(total, 0.975)),
                # chance of a count this low or lower, and this high or higher
                "chance_low": float(total[seen]),
                "chance_high": float(1 - total[seen - 1]),
            }
        )

    largest = daily_largest(time, tenth, first, len(moments))
    happened = outcome(largest, STRIKES)
    hit = largest[:, None] >= STRIKES
    logs = {k: log_score(classes(v), happened) for k, v in none.items()}
    brier = {k: (1 - v - hit) ** 2 for k, v in none.items()}
    gains = {
        f"{a}_minus_{b}": asdict(mean_interval(logs[a] - logs[b], BLOCK, DRAWS))
        for a, b in (("etas", "B2"), ("etas", "B1"), ("etas", "B3"), ("etas", "frozen"))
    }
    quiet = largest_recent(time, tenth, moments)
    return {
        "days": len(moments),
        "first": f"{datetime.fromtimestamp(first * DAY, UTC):%Y-%m-%d}",
        "last": f"{datetime.fromtimestamp((end - 1) * DAY, UTC):%Y-%m-%d}",
        "events": int(np.sum(time >= first)),
        "mean_log_score": {k: float(v.mean()) for k, v in logs.items()},
        "gain": gains,
        "gain_by_year": [
            {
                "year": int(y),
                **{
                    f"minus_{b}": float((logs["etas"] - logs[b])[years == y].mean())
                    for b in ("B1", "B2", "B3", "frozen")
                },
            }
            for y in np.unique(years)
        ],
        "gain_over_B2_by_recent_shock": [
            {
                "largest_of_last_7_days": name,
                "days": int(mask.sum()),
                "gain": float((logs["etas"] - logs["B2"])[mask].mean()) if mask.any() else None,
                "share_of_total_gain": float(
                    (logs["etas"] - logs["B2"])[mask].sum() / (logs["etas"] - logs["B2"]).sum()
                ),
            }
            for name, mask in (
                ("below 7.0", quiet < 70),
                ("7.0 to 7.7", (quiet >= 70) & (quiet < 78)),
                ("7.8 or more", quiet >= 78),
            )
        ],
        "strikes": [
            {
                "strike": float(s / 10),
                "days_reached": int(hit[:, k].sum()),
                "seen": float(hit[:, k].mean()),
                "forecast": {n: float((1 - v[:, k]).mean()) for n, v in none.items()},
                "brier": {n: float(b[:, k].mean()) for n, b in brier.items()},
                "brier_etas_minus_B2": asdict(
                    mean_interval(brier["etas"][:, k] - brier["B2"][:, k], BLOCK, DRAWS)
                ),
                "seen_minus_forecast": asdict(
                    mean_interval(hit[:, k] - 1 + none["etas"][:, k], BLOCK, DRAWS)
                ),
                "reliability": reliability(1 - none["etas"][:, k], hit[:, k]),
            }
            for k, s in enumerate(STRIKES)
        ],
        "counts": counts,
        "fits": [
            {
                "year": y,
                **dict(zip(NAMES, m.params.array().tolist(), strict=True)),
                "poisson_rate": m.rate,
                "largest_gradient": float(np.abs(m.fit.gradient).max()),
            }
            for y, m in models.items()
        ],
        "_series": {
            "moments": moments,
            "gain": logs["etas"] - logs["B2"],
            "none": none,
            "hit": hit,
        },
    }


def largest_recent(time: np.ndarray, tenth: np.ndarray, moments: np.ndarray) -> np.ndarray:
    first = np.searchsorted(time, moments - 7)
    last = np.searchsorted(time, moments)
    return np.array([tenth[a:b].max(initial=0) for a, b in zip(first, last, strict=True)])


def plot(result: dict[str, Any], out: Path) -> None:
    series = result["_series"]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)

    axis = axes[0]
    axis.plot(1970 + series["moments"] / 365.25, np.cumsum(series["gain"]), color=BLUE, lw=1.2)
    axis.axhline(0, color=MUTED, lw=0.8)
    axis.set_title("Summed log score, ETAS minus B2", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("year", color=MUTED)

    axis = axes[1]
    chance = 1 - series["none"]["etas"]
    for k, color, label in ((2, BLUE, "strike 5.6"), (5, ORANGE, "strike 6.2")):
        rows = [r for r in reliability(chance[:, k], series["hit"][:, k]) if r["days"] >= 20]
        x, y, n = (np.array([r[c] for r in rows]) for c in ("forecast", "seen", "days"))
        bar = 1.96 * np.sqrt(x * (1 - x) / n)  # around the forecast, if days were independent
        axis.errorbar(x, y, yerr=bar, fmt="o", color=color, ms=4, lw=1, label=label)
    axis.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Share of days reached, by forecast", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("forecast chance (groups of 20 days or more)", color=MUTED)

    axis = axes[2]
    rows = result["counts"]
    x = np.array([r["year"] for r in rows])
    low, high, mid = (np.array([r[c] for r in rows]) for c in ("low", "high", "expected"))
    axis.vlines(x, low, high, color=ORANGE, lw=5, alpha=0.45, label="95% of forecast")
    axis.plot(x, mid, "_", color=ORANGE, ms=9)
    axis.plot(x, [r["seen"] for r in rows], "o", color=BLUE, ms=4, label="counted")
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    axis.set_title("M5.0+ events per year", loc="left", color=INK, fontsize=10)
    if rows[-1]["days"] < 365:
        axis.set_xlabel(f"{rows[-1]['year']}: first {rows[-1]['days']} days", color=MUTED)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)


def main(folder: Path, out: Path, figures: Path, which: str) -> None:
    if which == "choice":
        result = run(folder, periods.CHOICE_START, periods.TEST_START, refit=False)
    elif which == "test":
        result = run(folder, periods.TEST_START, periods.MARKET_START, refit=True)
    else:
        raise SystemExit("choice or test")
    plot(result, figures / f"part-a-{which}.png")
    del result["_series"]
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
