"""How much do later changes of the catalogue matter? See "Changes" in docs/evaluation-rule.md.

python bench/revisions.py DATA/usgs DATA/versions results/revisions.json paper/figures/revisions.png

Part A uses magnitudes as they were downloaded in December 2026. Someone who makes the forecast on
the day sees early magnitudes, lacks the latest events, and sees events that are deleted later.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quakeprices import periods
from quakeprices.catalog import DAY, day, distance_km, load, tenths
from quakeprices.daily import LOW, STRIKES, etas, fit_before
from quakeprices.score import classes, daily_largest, log_score, mean_interval, outcome
from quakeprices.versions import Event, first_public, known, load_deleted, load_events, public

FIRST_VERSIONS = day("2026-08-25")
SETTLED = day("2026-10-01")  # events before this had at least eleven weeks to be revised
LAST = day("2026-12-17")
BLOCK = 7.0
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230"


def delays(minutes: np.ndarray) -> dict[str, float]:
    return {
        "events": len(minutes),
        "median": float(np.median(minutes)),
        "q90": float(np.quantile(minutes, 0.9)),
        "q99": float(np.quantile(minutes, 0.99)),
        "largest": float(minutes.max()),
    }


def changes(first: np.ndarray, last: np.ndarray) -> dict[str, Any]:
    """Final minus first magnitude in tenths, for events of at least 5.0 at either end."""
    step = last - first
    low = round(LOW * 10)
    return {
        "events": len(step),
        "final_minus_first": {str(k): int(v) for k, v in sorted(Counter(step.tolist()).items())},
        "unchanged": float(np.mean(step == 0)),
        "by_one_tenth": float(np.mean(np.abs(step) == 1)),
        "by_two_or_more": float(np.mean(np.abs(step) >= 2)),
        "mean_in_tenths": float(step.mean()),
        "rose_to_5": int(np.sum((first < low) & (last >= low))),
        "fell_below_5": int(np.sum((first >= low) & (last < low))),
    }


def main(usgs: Path, folder: Path, out: Path, figure: Path) -> None:
    catalog = load(usgs)[0].before(LAST)
    events = load_events(folder)
    recent = catalog.since(FIRST_VERSIONS)
    index = {name: i for i, name in enumerate(recent.id)}
    if {e.id for e in events} != set(index):
        raise SystemExit("the versions and the catalogue do not hold the same events")
    order = np.array([index[e.id] for e in events])
    last = [public(e, np.inf) for e in events]
    rebuilt = np.array([v.mag if v else np.nan for v in last])
    agree = int(np.sum(rebuilt == recent.mag[order]))

    removed = load_deleted(folder)
    twin = [
        bool(
            np.any(
                (np.abs(recent.time - d.time) * 86400 < 100)
                & (distance_km(recent.lat, recent.lon, d.lat, d.lon) < 1000)
            )
        )
        for d in removed
    ]
    phantom = [d for d, t in zip(removed, twin, strict=True) if not t]

    final, time = tenths(recent.mag[order]), recent.time[order]
    starts = [first_public(e) for e in events]
    first = tenths(np.array([v.mag for v in starts]))
    wait = (np.array([v.indexed for v in starts]) - time) * 1440
    top = np.array(
        [max(tenths(np.array([p.mag])).item() for p in shown_ever(e)) for e in events]
    )  # the largest magnitude ever shown
    ever = np.maximum(top, final) >= round(LOW * 10)
    large = final >= 55
    both = [
        (public(e, v.indexed + 1.0), public(e, v.indexed + 1.0, "sent"))
        for e, v in zip(events, starts, strict=True)
    ]

    moments = np.arange(periods.MARKET_START, LAST)
    whole = catalog.at_least(LOW)
    t, m = whole.time, tenths(whole.mag)
    model = fit_before(t, m, day("2026-01-01"))
    old = t < FIRST_VERSIONS
    shown_at = {e.id: v.indexed for e, v in zip(events, starts, strict=True)}
    seen_from = np.array([shown_at.get(i, -np.inf) for i in whole.id])

    none: dict[str, np.ndarray] = {"download": etas(model, t, m, moments)}
    published, asof = [], []
    for moment in moments:
        there = seen_from <= moment
        published.append(etas(model, t[there], m[there], np.array([moment]))[0])
        kt, km = known(events, phantom, moment, LOW)
        asof.append(
            etas(model, np.append(t[old], kt), np.append(m[old], km), np.array([moment]))[0]
        )
    none["without_unpublished"], none["as_public"] = np.array(published), np.array(asof)

    days = len(moments)
    largest = daily_largest(t, m, moments[0], days)
    happened = outcome(largest, STRIKES)
    logs = {k: log_score(classes(v), happened) for k, v in none.items()}
    differences = {}
    for name in ("without_unpublished", "as_public"):
        gap = none["download"] - none[name]  # chance of reaching the strike: name minus download
        differences[name] = {
            "strikes": [
                {
                    "strike": float(s / 10),
                    "mean": float(gap[:, k].mean()),
                    "mean_absolute": float(np.abs(gap[:, k]).mean()),
                    "largest": float(np.abs(gap[:, k]).max()),
                }
                for k, s in enumerate(STRIKES)
            ],
            "days_with_a_difference_over_0.01": int(np.sum(np.abs(gap).max(axis=1) > 0.01)),
            "log_score_minus_download": asdict(mean_interval(logs[name] - logs["download"], BLOCK)),
        }

    outcomes = []
    for hours, with_deleted in itertools.product((0, 5, 15), (True, False)):
        then = np.zeros(days, np.int64)
        for d, moment in enumerate(moments):
            kt, km = known(events, phantom * with_deleted, moment + 1 + hours / 24, LOW)
            then[d] = daily_largest(kt, km, moment, 1)[0]
        a, b = then[:, None] >= STRIKES, largest[:, None] >= STRIKES
        outcomes.append(
            {
                "hours_after_the_day": hours,
                "with_deleted_events": with_deleted,
                "days_in_another_class": int(np.sum(outcome(then, STRIKES) != happened)),
                "strikes_reached_then_not_now": int(np.sum(a & ~b)),
                "strikes_reached_now_not_then": int(np.sum(~a & b)),
            }
        )

    result = {
        "events": len(events),
        "rebuilt_magnitude_equals_catalogue": agree,
        "versions": sum(len(e.versions) for e in events),
        "events_with_one_version": sum(len(e.versions) == 1 for e in events),
        "delay_minutes": {
            "final_below_5.5": delays(wait[~large]),
            "final_5.5_or_more": delays(wait[large]),
        },
        "published_after_a_day": {
            "events": int(np.sum(wait > 1440)),
            "of_5_or_more": int(np.sum((wait > 1440) & (final >= 50))),
            **code_age(events, time, wait),
        },
        "indexed_minus_sent_seconds": {
            "median": float(np.median(index_lag(events))),
            "q99": float(np.quantile(index_lag(events), 0.99)),
            "largest": float(index_lag(events).max()),
        },
        "magnitude_after_a_day_depends_on_the_clock": sum(
            (a.mag if a else None) != (b.mag if b else None) for a, b in both
        ),
        "changes": {
            "all": changes(first[ever], final[ever]),
            "before_october": changes(
                first[ever & (time < SETTLED)], final[ever & (time < SETTLED)]
            ),
        },
        "final_4.5_to_4.6": {
            "events": int(np.sum(final <= 46)),
            "once_5_or_more": int(np.sum((final <= 46) & (top >= 50))),
        },
        "deleted": {
            "events": len(removed),
            "of_5_or_more": sum(d.mag >= LOW for d in removed),
            "with_a_twin": sum(twin),
            "without_a_twin_of_5_or_more": [
                {"time": iso(d.time), "mag": d.mag, "removed": iso(d.removed), "id": d.id}
                for d in phantom
                if d.mag >= LOW
            ],
        },
        "days": days,
        "outcomes": outcomes,
        "forecasts": differences,
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    plot(first[ever], final[ever], none["download"] - none["as_public"], figure)


def shown_ever(event: Event) -> list[Any]:
    """Every version that was the one shown at some time."""
    shown = [public(event, v.indexed) for v in event.versions]
    return [v for v in shown if v is not None]


def iso(moment: float) -> str:
    return f"{datetime.fromtimestamp(moment * DAY, UTC):%Y-%m-%d %H:%M}"


def code_age(events: list[Event], time: np.ndarray, wait: np.ndarray) -> dict[str, float]:
    """Were late events really late, or has the service dropped their early versions?

    Codes of one series are serial numbers (base 36). So the code of a late event tells when it was
    created: between the prompt events with neighbouring codes. A dropped early version would show
    as a code from the time of the earthquake itself.
    """
    ages: list[float] = []
    for series in ("us6000", "us7000"):
        mine = np.array([e.id.startswith(series) for e in events])
        code = np.array([int(e.id[6:], 36) if m else 0 for e, m in zip(events, mine, strict=True)])
        prompt = np.flatnonzero(mine & (wait < 1440))
        prompt = prompt[np.argsort(code[prompt])]
        late = np.flatnonzero(mine & (wait > 1440))
        place = np.minimum(np.searchsorted(code[prompt], code[late]), len(prompt) - 1)
        ages += (time[prompt[place]] - time[late]).tolist()
    return {
        "codes_compared": len(ages),
        "code_issued_days_after_origin_median": float(np.median(ages)),
        "share_of_codes_issued_over_a_day_after": float(np.mean(np.array(ages) > 1)),
    }


def index_lag(events: list[Event]) -> np.ndarray:
    return np.array([(v.indexed - v.sent) * 86400 for e in events for v in e.versions])


def plot(first: np.ndarray, final: np.ndarray, gap: np.ndarray, out: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color=GRID, lw=0.6, axis="y")
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)
    step = final - first
    values = np.arange(step.min(), step.max() + 1)
    bars = axes[0].bar(values / 10, [np.sum(step == v) for v in values], width=0.08, color=BLUE)
    axes[0].bar_label(bars, fontsize=7, color=MUTED)
    axes[0].set_title("Final minus first public magnitude, events", loc="left", fontsize=10)
    axes[0].set_xlabel("magnitude units", color=MUTED)
    x = np.arange(len(STRIKES))
    axes[1].axhline(0, color=MUTED, lw=0.8)
    for row in gap:
        axes[1].plot(x, row, ".", color=BLUE, ms=3, alpha=0.35)
    axes[1].plot(x, gap.mean(axis=0), "_", color=ORANGE, ms=14, mew=2, label="mean")
    axes[1].set_xticks(x, [f"{s / 10:.1f}" for s in STRIKES])
    axes[1].set_xlabel("strike", color=MUTED)
    axes[1].set_title("Chance as public that day, minus later data", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
