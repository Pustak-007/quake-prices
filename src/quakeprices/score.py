"""Scores of daily forecasts, and intervals for their means when days are not independent.

A day's forecast is a chance for each class of the largest magnitude: below the first strike, the
steps between strikes, and the last strike or more. The log score is the log of the chance given to
the class that happened; higher is better. It depends on the forecast of the whole ladder, so it
counts each day once, while scores per strike repeat the same earthquake up to ten times.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def classes(none: np.ndarray) -> np.ndarray:
    """Chances of the classes, from P(nothing reaches the strike) per day (row) and strike."""
    edges = np.hstack([np.zeros((len(none), 1)), none, np.ones((len(none), 1))])
    result: np.ndarray = np.diff(edges, axis=1)
    if result.min() < 0:
        raise ValueError("a higher strike cannot be more likely than a lower one")
    return result


def outcome(largest: np.ndarray, strikes: np.ndarray) -> np.ndarray:
    """The class of each day's largest magnitude; both in tenths."""
    result: np.ndarray = np.searchsorted(strikes, largest, side="right")
    return result


def daily_largest(time: np.ndarray, tenth: np.ndarray, first: float, days: int) -> np.ndarray:
    """Largest magnitude of each UTC day from ``first``, in tenths; 0 if there was no event."""
    largest = np.zeros(days, np.int64)
    inside = (time >= first) & (time < first + days)
    np.maximum.at(largest, np.floor(time[inside] - first).astype(int), tenth[inside])
    return largest


def log_score(chances: np.ndarray, happened: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):  # a class called impossible that happens scores -inf
        result: np.ndarray = np.log(chances[np.arange(len(happened)), happened])
    return result


@dataclass(frozen=True)
class Mean:
    value: float
    low: float
    high: float


def bootstrap_means(
    values: np.ndarray, block: float, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Means of resampled series: stationary bootstrap (Politis and Romano 1994).

    Blocks start anywhere, have geometric lengths with mean ``block`` and wrap around the end. Rows
    of ``values`` are days, so columns keep their dependence on each other.
    """
    n = len(values)
    flat = values.reshape(n, -1)
    out = np.empty((draws, flat.shape[1]))
    for d in range(draws):
        fresh = rng.random(n) < 1 / block
        fresh[0] = True
        starts = np.flatnonzero(fresh)
        begin = rng.integers(0, n, len(starts))
        place = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
        index = (begin[place] + np.arange(n) - starts[place]) % n
        out[d] = flat[index].mean(axis=0)
    return out.reshape(draws, *values.shape[1:])


def mean_interval(
    values: np.ndarray, block: float, draws: int = 10_000, seed: int = 0, level: float = 0.95
) -> Mean:
    means = bootstrap_means(values, block, draws, np.random.default_rng(seed))
    low, high = np.quantile(means, [0.5 - level / 2, 0.5 + level / 2])
    return Mean(float(values.mean()), float(low), float(high))


RELIABILITY_EDGES = np.array([0, 0.02, 0.05, *np.arange(1, 10) / 10, 1.0])


def reliability(chance: np.ndarray, hit: np.ndarray) -> list[dict[str, float]]:
    """Days grouped by the forecast chance: how many, the mean forecast, and the share of hits."""
    group = np.clip(np.searchsorted(RELIABILITY_EDGES, chance, side="right") - 1, 0, 11)
    rows = []
    for g in np.unique(group):
        mine = group == g
        rows.append(
            {
                "from": float(RELIABILITY_EDGES[g]),
                "days": int(mine.sum()),
                "forecast": float(chance[mine].mean()),
                "seen": float(hit[mine].mean()),
            }
        )
    return rows
