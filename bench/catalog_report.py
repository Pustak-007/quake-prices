"""Completeness and magnitude law of the catalogue before the test period.

    python bench/catalog_report.py DATA results/catalog.json

DATA is the folder written by ``quakeprices fetch-comcat``. Everything is computed from events
before ``TEST_START``; the totals of the download are the only numbers that cover later years.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from quakeprices import periods
from quakeprices.catalog import Catalog, day, load, tenths
from quakeprices.completeness import after_large_shocks, all_methods, small_share
from quakeprices.magnitudes import (
    aki_density_b,
    at_least,
    corner_interval,
    fit_plain,
    fit_tapered,
    histogram,
)

LOW = 4.5
EDGES = ["1973", "1980", "1990", "2000", "2005", "2011", "2016"]
ERAS = [(f"{a}-01-01", f"{b}-01-01") for a, b in itertools.pairwise(EDGES)]
SINCE = np.array([0, 1 / 24, 3 / 24, 0.5, 1, 3, 10, 30, 100, 300])


def counts_from(bins: np.ndarray) -> dict[str, int]:
    return {str(m): int(np.sum(bins >= 10 * m)) for m in (4.5, 5, 5.5, 6, 6.5, 7)}


def b_by_cut(catalog: Catalog) -> list[dict[str, float]]:
    rows = []
    for cut in np.arange(4.5, 6.51, 0.1):
        counts = histogram(tenths(catalog.at_least(cut).mag), cut)
        fit = fit_plain(counts, cut)
        rows.append({"cut": round(float(cut), 1), "n": fit.n, "b": fit.law.b, "error": fit.b_error})
    return rows


def law(catalog: Catalog, low: float) -> dict[str, object]:
    bins = tenths(catalog.at_least(low).mag)
    counts = histogram(bins, low)
    plain, bent = fit_plain(counts, low), fit_tapered(counts, low)
    strikes = np.arange(round(10 * low), 92) / 10
    years = (periods.TEST_START - catalog.time[0]) / 365.25
    return {
        "low": low,
        "n": plain.n,
        "years": years,
        "plain": {"b": plain.law.b, "b_error": plain.b_error, "loglik": plain.log_likelihood},
        "b_if_rounding_is_ignored": aki_density_b(bins / 10, low),
        "tapered": {
            "b": bent.law.b,
            "corner": bent.law.corner,
            "corner_interval": corner_interval(counts, low),
            "loglik": bent.log_likelihood,
            "ratio": bent.ratio,
            "p_value_of_plain": bent.p_value,
        },
        "exceedance": [
            {
                "magnitude": float(m),
                "seen": int(np.sum(bins >= round(10 * m))),
                "plain": float(plain.n * at_least(plain.law, np.array([m]))[0]),
                "tapered": float(plain.n * at_least(bent.law, np.array([m]))[0]),
            }
            for m in strikes
        ],
    }


def shadow(catalog: Catalog, low: float, high: float) -> dict[str, object]:
    stacks, used = after_large_shocks(catalog, low, high, SINCE)
    rows = []
    for k, bins in enumerate(stacks):
        row: dict[str, object] = {"from_day": SINCE[k], "to_day": SINCE[k + 1], "n": len(bins)}
        if len(bins):
            row.update(all_methods(np.bincount(bins - 45), LOW))
            row["small_share"], row["n_from_5"] = small_share(bins, 5.0, 5.5)
        rows.append(row)
    return {"from_mag": low, "to_mag": high, "shocks": used, "since": rows}


def main(folder: Path, out: Path) -> None:
    catalog, counts = load(folder)
    past = catalog.before(periods.TEST_START)
    last_decimal = np.abs(past.mag * 10 - np.round(past.mag * 10)) > 1e-6
    eras = []
    for start, end in ERAS:
        era = past.since(day(start)).before(day(end))
        bins = tenths(era.mag)
        years = (day(end) - day(start)) / 365.25
        eras.append(
            {
                "from": start,
                "to": end,
                "per_year": {
                    str(m): float(np.sum(bins >= 10 * m) / years) for m in (4.5, 5, 5.5, 6, 7)
                },
                **all_methods(histogram(bins, LOW), LOW),
                "small_share": small_share(bins, 5.0, 5.5)[0],
                "b_by_cut": b_by_cut(era),
                "types_from_5": dict(Counter(era.at_least(5.0).mag_type.tolist()).most_common(8)),
            }
        )
    by_year = []
    for year in range(1973, 2016):
        one = past.since(day(f"{year}-01-01")).before(day(f"{year + 1}-01-01"))
        bins = tenths(one.mag)
        by_year.append(
            {
                "year": year,
                **{str(m): int(np.sum(bins >= 10 * m)) for m in (4.5, 5, 5.5, 6, 6.5, 7)},
            }
        )
    from_5 = past.at_least(5.0)
    result = {
        "download": counts,
        "before_test": len(past),
        "two_decimals": int(last_decimal.sum()),
        "automatic_from_5": int(np.sum(~from_5.reviewed)),
        "same_moment_from_5": int(np.sum(np.diff(from_5.time) == 0)),
        "longest_gap_days_from_5": float(np.diff(from_5.time).max()),
        "eras": eras,
        "by_year": by_year,
        "law": [law(past, 5.0), law(past, 5.5), law(past.since(day("1990-01-01")), 5.0)],
        "after_large": [shadow(past, 7.0, 7.5), shadow(past, 7.5, 8.0), shadow(past, 8.0, 9.9)],
    }
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
