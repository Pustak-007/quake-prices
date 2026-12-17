"""An invented catastrophe bond on the largest magnitude: chance, risk load and spread.

    python bench/cat_bond.py DATA/usgs results/cat_bond.json

Terms and parameters are fixed in docs/evaluation-rule.md. Nothing here is compared with a price.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2

from quakeprices.catalog import DAY, day, load, tenths
from quakeprices.daily import FIT_START, LAW_START, LOW, fit_before
from quakeprices.forecast import poisson_none, states
from quakeprices.layers import YEAR, Load, expected_loss, loaded, par_spread, reached
from quakeprices.magnitudes import MagnitudeLaw, at_least, fit_plain, fit_tapered, histogram

LEVELS = np.arange(86, 91)  # each takes a fifth of the principal
DIGITALS = np.array([75, 80, 85, 90])
YEARS = 3
MAIN = "student_table_1"
LOADS = {  # Galeotti, Guertler and Winkelvos, working paper IF29V4 (2011), Tables 1 and 2
    "student_table_1": Load(0.471, 7),
    "student_table_2": Load(0.499, 8),
    "normal_table_1": Load(0.673),
    "normal_table_2": Load(0.648),
}
END = day("2026-12-17")
JOIN = 65  # where the straight tail of the empirical law starts


def bond(chance: np.ndarray) -> dict[str, Any]:
    spreads = {k: par_spread(loaded(chance, q)) for k, q in LOADS.items()}
    plain = par_spread(chance)
    return {
        "chance_of_any_loss": float(chance[-1, 0]),
        "chance_of_total_loss": float(chance[-1, -1]),
        "expected_loss": float(expected_loss(chance)[-1]),
        "spread_without_load": plain,
        "spread": spreads,
        "multiple": {k: v / plain for k, v in spreads.items()},
    }


def main(folder: Path, out: Path) -> None:
    catalog = load(folder)[0].at_least(LOW).before(END)
    time, tenth = catalog.time, tenths(catalog.mag)
    model = fit_before(time, tenth, day("2026-01-01"))
    counts = histogram(tenth[(time >= LAW_START) & (time < day("2026-01-01"))], LOW)
    laws: dict[str, MagnitudeLaw] = {
        "empirical": model.law,
        "plain": fit_plain(counts, LOW).law,
        "tapered": fit_tapered(counts, LOW).law,
    }
    tested = (time >= day("2016-01-01")) & (time < day("2026-09-02"))
    top = int(np.flatnonzero(tested)[np.argmax(tenth[tested])])
    starts = {"end_of_data": END, "after_the_largest": float(np.ceil(time[top]))}
    history = np.array(sorted(starts.values()))
    state = dict(zip(history, states(model.params, time, tenth / 10 - LOW, history), strict=True))

    rows = []
    for law_name, law in laws.items():
        for start, moment in starts.items():
            rows.append(
                {
                    "law": law_name,
                    "start": start,
                    **bond(reached(model.params, law, state[moment], LEVELS, YEARS)),
                }
            )
        years = np.arange(1, YEARS + 1) * YEAR
        memoryless = 1 - poisson_none(law, model.rate * years, LEVELS)
        rows.append({"law": law_name, "start": "poisson", **bond(memoryless)})

    used = state[starts["end_of_data"]]
    digital = {k: reached(model.params, law, used, DIGITALS, 1) for k, law in laws.items()}
    coarse = reached(model.params, laws["empirical"], used, LEVELS, YEARS, 200)
    fine = reached(model.params, laws["empirical"], used, LEVELS, YEARS, 400)
    span = (END - day("1973-01-01")) / YEAR
    result = {
        "years": YEARS,
        "attachment": 8.5,
        "exhaustion": 9.0,
        "main_load": MAIN,
        "loads": {k: asdict(v) for k, v in LOADS.items()},
        "fit_start": date(FIT_START),
        "starts": {k: date(v) for k, v in starts.items()},
        "largest_of_test_years": float(tenth[top] / 10),
        "bond": rows,
        "digital": [
            {
                "level": float(level / 10),
                "years_with_one_since_1973": years_with(time, tenth, int(level)),
                "chance": {n: float(c[0, k]) for n, c in digital.items()},
                "loaded": {
                    n: {q: float(loaded(c, w)[0, k]) for q, w in LOADS.items()}
                    for n, c in digital.items()
                },
            }
            for k, level in enumerate(DIGITALS)
        ],
        "tail_check": tail_check(tenth, laws),
        "losses_since_1973": int(np.sum(tenth >= LEVELS[0])),
        "years_of_catalogue": float(span),
        "largest_relative_change_with_half_the_grid": float(np.max(np.abs(coarse / fine - 1))),
    }
    out.write_text(json.dumps(result, indent=1) + "\n")


def tail_check(tenth: np.ndarray, laws: dict[str, MagnitudeLaw]) -> list[dict[str, Any]]:
    """Events since 1973 against each law, given how many reached 6.5 (added after the first run).

    The laws are fitted to events from 2005 on, so most of these years are new to them. The interval
    is the exact one for a Poisson count, and treats large events as independent.
    """
    joined = int(np.sum(tenth >= JOIN))
    rows = []
    for level in (70, 75, 80, 85, 90):
        seen = int(np.sum(tenth >= level))
        rows.append(
            {
                "level": level / 10,
                "seen": seen,
                "low": float(chi2.ppf(0.025, 2 * seen) / 2),
                "high": float(chi2.ppf(0.975, 2 * seen + 2) / 2),
                "expected": {
                    n: float(
                        joined
                        * at_least(w, np.array(level / 10))
                        / at_least(w, np.array(JOIN / 10))
                    )
                    for n, w in laws.items()
                },
            }
        )
    return rows


def years_with(time: np.ndarray, tenth: np.ndarray, level: int) -> int:
    """Calendar years with at least one such event, which is what a yearly contract pays on."""
    hit = time[tenth >= level]
    return len({datetime.fromtimestamp(t * DAY, UTC).year for t in hit})


def date(moment: float) -> str:
    return f"{datetime.fromtimestamp(moment * DAY, UTC):%Y-%m-%d}"


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
