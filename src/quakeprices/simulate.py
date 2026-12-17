"""Simulated ETAS catalogues, generation by generation.

A catalogue is a forest: background events arrive at a constant rate, and each event has a Poisson
number of direct aftershocks that does not depend on anything else (Hawkes and Oakes 1974). So no
thinning is needed, and nothing is approximated. Magnitudes are drawn in bins of 0.1 from any law
of ``magnitudes.py`` and their binned value is what excites, as in the fit.
"""

from __future__ import annotations

import numpy as np

from .etas import Params, kernel_integral, kernel_wait
from .magnitudes import MagnitudeLaw, sample


def branching_ratio(
    params: Params, law: MagnitudeLaw, horizon: float = np.inf, largest: float = 10.0
) -> float:
    """Mean number of direct aftershocks of an event within ``horizon`` days.

    At 1 or more the process grows without bound if it is given that long. With p <= 1 this happens
    for every process at some horizon.
    """
    tenth = np.arange(round(law.low * 10), round(largest * 10) + 1)
    survival = law.survival(np.append(tenth, tenth[-1] + 1) / 10 - 0.05)
    mass = survival[:-1] - survival[1:]
    mean_boost = float(np.exp(params.alpha * (tenth / 10 - law.low)) @ mass)
    if np.isinf(horizon):
        tail = params.c ** (1 - params.p) / (params.p - 1) if params.p > 1 else np.inf
    else:
        tail = float(kernel_integral(np.array(horizon), params.c, params.p))
    return float(params.k * mean_boost * tail)


def simulate(
    params: Params,
    law: MagnitudeLaw,
    start: float,
    end: float,
    rng: np.random.Generator,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    limit: int = 5_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Times and magnitudes (tenths) in [start, end), ascending.

    ``history`` holds times and magnitudes (tenths) before ``start``, which go on producing
    aftershocks. Only aftershocks inside the window are drawn, by inverting the kernel between the
    two ends, so a long history costs little.
    """
    n = rng.poisson(params.mu * (end - start))
    times, mags = rng.uniform(start, end, n), sample(law, n, rng)
    parents_t, parents_m = times, mags
    if history is not None:
        parents_t = np.concatenate([parents_t, history[0]])
        parents_m = np.concatenate([parents_m, history[1]])
    all_t, all_m = [times], [mags]
    total = n
    while len(parents_t):
        low = kernel_integral(np.maximum(start - parents_t, 0), params.c, params.p)
        high = kernel_integral(end - parents_t, params.c, params.p)
        mean = params.k * np.exp(params.alpha * (parents_m / 10 - law.low)) * (high - low)
        children = rng.poisson(mean)
        parent = np.repeat(np.arange(len(parents_t)), children)
        u = low[parent] + (high - low)[parent] * rng.random(len(parent))
        t = parents_t[parent] + kernel_wait(u, params.c, params.p)
        t = np.clip(t, start, np.nextafter(end, start))  # rounding at the two ends
        m = sample(law, len(t), rng)
        total += len(t)
        if total > limit:
            raise RuntimeError("the simulated sequence does not die out; check the branching ratio")
        all_t.append(t)
        all_m.append(m)
        parents_t, parents_m = t, m
    time, mag = np.concatenate(all_t), np.concatenate(all_m)
    order = np.argsort(time, kind="stable")
    return time[order], mag[order]
