"""Above which magnitude does the catalogue contain everything?

Three estimates of the magnitude of completeness Mc, because each can fail in its own way:

* ``max_curvature``: the fullest 0.1 bin (Wiemer and Wyss 2000). Too low when detection fades
  slowly, so 0.2 is commonly added (Woessner and Wiemer 2005).
* ``goodness_of_fit``: the lowest cut-off above which a Gutenberg-Richter law reproduces at least
  95% of the cumulative counts (Wiemer and Wyss 2000).
* ``b_stability``: the lowest cut-off whose b agrees with the mean b of the five cut-offs from it
  upwards, within one standard error (Cao and Gao 2002, with the error as in Woessner and Wiemer).

All take counts per 0.1 starting at ``low`` and return a magnitude, or None if no cut-off passes.
A catalogue downloaded from M4.5 up cannot show an Mc below 4.5.
"""

from __future__ import annotations

import itertools

import numpy as np

from .catalog import Catalog, distance_km, tenths
from .magnitudes import Plain, at_least, fit_plain

MIN_EVENTS = 50  # fewer above a cut-off say nothing about its b


def max_curvature(counts: np.ndarray, low: float) -> float | None:
    return round(low + 0.1 * int(np.argmax(counts)), 1) if counts.sum() >= MIN_EVENTS else None


def misfit(counts: np.ndarray, low: float) -> float:
    """Share of the cumulative counts that the fitted law puts in the wrong place, 0 to 1."""
    law = Plain(fit_plain(counts, low).law.b, low)
    seen = np.cumsum(counts[::-1])[::-1]
    fitted = counts.sum() * at_least(law, low + 0.1 * np.arange(len(counts)))
    return float(np.abs(seen - fitted).sum() / seen.sum())


def goodness_of_fit(counts: np.ndarray, low: float, share: float = 0.95) -> float | None:
    for k in range(len(counts)):
        rest = counts[k:]
        if rest.sum() < MIN_EVENTS:
            return None
        if misfit(rest, low + 0.1 * k) <= 1 - share:
            return round(low + 0.1 * k, 1)
    return None


def b_stability(counts: np.ndarray, low: float) -> float | None:
    for k in range(len(counts) - 4):
        if counts[k + 4 :].sum() < MIN_EVENTS:
            return None
        fits = [fit_plain(counts[k + j :], low + 0.1 * (k + j)) for j in range(5)]
        if abs(np.mean([f.law.b for f in fits]) - fits[0].law.b) <= fits[0].b_error:
            return round(low + 0.1 * k, 1)
    return None


def all_methods(counts: np.ndarray, low: float) -> dict[str, float | None]:
    return {
        "max_curvature": max_curvature(counts, low),
        "goodness_of_fit": goodness_of_fit(counts, low),
        "b_stability": b_stability(counts, low),
    }


def after_large_shocks(
    catalog: Catalog,
    from_mag: float,
    to_mag: float,
    edges_days: np.ndarray,
    km_per_rupture: float = 2.0,
) -> tuple[list[np.ndarray], int]:
    """Magnitudes (tenths) near and after every shock in [from_mag, to_mag), by time since it.

    Coda waves and overlapping signals hide small events for hours after a large one. Nearby means
    within ``km_per_rupture`` rupture lengths, ``10**(0.5 M - 1.8)`` km each (Utsu 1961).
    Shocks that follow a larger one within 30 days in the same circle are left out: they sit inside
    somebody else's sequence.
    """
    big = tenths(catalog.mag)
    stacked: list[list[np.ndarray]] = [[] for _ in edges_days[1:]]
    used = 0
    for i in np.flatnonzero((big >= round(10 * from_mag)) & (big < round(10 * to_mag))):
        radius = km_per_rupture * 10 ** (0.5 * catalog.mag[i] - 1.8)
        near = distance_km(catalog.lat, catalog.lon, catalog.lat[i], catalog.lon[i]) <= radius
        since = catalog.time - catalog.time[i]
        if np.any(near & (since < 0) & (since > -30) & (catalog.mag > catalog.mag[i])):
            continue
        used += 1
        for k, (start, end) in enumerate(itertools.pairwise(edges_days)):
            stacked[k].append(big[near & (since > 0) & (since >= start) & (since < end)])
    return [np.concatenate(s) if s else np.zeros(0, np.int64) for s in stacked], used


def small_share(bins: np.ndarray, low: float, split: float) -> tuple[float, int]:
    """Share of events at or above ``low`` that are below ``split``. Missing small ones lower it."""
    above = bins[bins >= round(10 * low)]
    return (float(np.mean(above < round(10 * split))) if len(above) else np.nan), len(above)
