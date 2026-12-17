"""How exact and how fast is the semi-analytic forecast, next to plain simulation?

    python bench/forecast_check.py DATA results/forecast_check.json

Uses the model fitted to the years before 2016 and three real histories: the midnight after the
largest shock of 2005 to 2015, the midnight with the fewest events in the 30 days before it, and
2016-01-01. No event of the test years is used.
"""

from __future__ import annotations

import json
import platform
import sys
import time as clock
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from quakeprices import periods
from quakeprices.catalog import day, load, tenths
from quakeprices.daily import LOW, STRIKES, Model, fit_before
from quakeprices.forecast import POINTS, below, solve, states
from quakeprices.simulate import simulate

PARTS, DRAWS = 8, 25_000
FINE = 3200


def one(job: tuple[Model, np.ndarray, np.ndarray, float, int]) -> np.ndarray:
    model, time, tenth, moment, seed = job
    rng = np.random.default_rng([seed, int(moment)])
    largest = np.zeros(DRAWS)
    for i in range(DRAWS):
        _, mag = simulate(model.params, model.law, moment, moment + 1, rng, (time, tenth))
        largest[i] = mag.max(initial=0)
    hits: np.ndarray = (largest[:, None] >= STRIKES).sum(axis=0)
    return hits


def best_seconds(work: Any, repeats: int = 20) -> float:
    times = []
    for _ in range(repeats):
        start = clock.perf_counter()
        work()
        times.append(clock.perf_counter() - start)
    return min(times)


def main(folder: Path, out: Path) -> None:
    catalog = load(folder)[0].at_least(LOW).before(periods.TEST_START)
    time, tenth = catalog.time, tenths(catalog.mag)
    model = fit_before(time, tenth, periods.TEST_START)
    days = np.arange(day("2005-01-01"), periods.TEST_START)
    recent = time >= days[0]
    after = float(np.ceil(time[recent][np.argmax(tenth[recent])]))
    month = np.searchsorted(time, days) - np.searchsorted(time, days - 30)
    moments = {
        "after_the_largest_shock": after,
        "after_the_quietest_month": float(days[np.argmin(month)]),
        "2016-01-01": periods.TEST_START,
    }
    weights = below(model.law, STRIKES)
    excess = tenth / 10 - LOW

    def chances(points: int, moment: float) -> np.ndarray:
        window = solve(model.params, model.law, 1.0, weights, points)
        state = states(model.params, time, excess, np.array([moment]))
        result: np.ndarray = -np.expm1(window.log_none(state)[0])
        return result

    cases = {}
    for name, moment in moments.items():
        past = time < moment
        jobs = [(model, time[past], tenth[past], moment, s) for s in range(PARTS)]
        with ProcessPoolExecutor(4) as pool:
            hits = sum(pool.map(one, jobs))
        n = PARTS * DRAWS
        exact, used = chances(FINE, moment), chances(POINTS, moment)
        cases[name] = {
            "forecast": used.tolist(),
            "simulated": (hits / n).tolist(),
            "z": ((hits / n - exact) / np.sqrt(exact * (1 - exact) / n)).tolist(),
            "largest_grid_error": {
                str(p): float(np.abs(chances(p, moment) - exact).max()) for p in (50, 100, 200, 400)
            },
        }
    all_days = states(model.params, time, excess, days)
    window = solve(model.params, model.law, 1.0, weights)
    rng = np.random.default_rng(0)
    simulated = best_seconds(
        lambda: simulate(
            model.params, model.law, periods.TEST_START, periods.TEST_START + 1, rng, (time, tenth)
        ),
        200,
    )
    result = {
        "machine": f"{platform.system()} {platform.machine()}",
        "strikes": (STRIKES / 10).tolist(),
        "draws_per_case": PARTS * DRAWS,
        "grid_points_used": POINTS,
        "cases": cases,
        "seconds": {
            "solve_once_per_model": best_seconds(
                lambda: solve(model.params, model.law, 1.0, weights)
            ),
            "memory_of_the_history_for_all_days": best_seconds(
                lambda: states(model.params, time, excess, days), 5
            ),
            "forecasts_for_all_days": best_seconds(lambda: np.exp(window.log_none(all_days))),
            "one_simulated_day": simulated,
        },
        "days": len(days),
        "past_events": len(time),
    }
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
