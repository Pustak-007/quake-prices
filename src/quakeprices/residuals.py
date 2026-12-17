"""Is the fitted rate right? Time rescaling and what it should look like.

If the model is true, the expected number of events up to each event, ``compensator``, is a Poisson
process of rate one (Papangelou; Ogata 1988 for earthquakes). Its steps are then independent and
exponential with mean one. The p-values ignore that five parameters were fitted to the same data,
which makes them a little too kind to the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kstest, norm


@dataclass(frozen=True)
class Residuals:
    n: int
    step_mean: float
    ks_distance: float  # largest distance between the distribution of steps and the exponential
    ks_p: float
    lag_correlation: float  # between neighbouring steps, after mapping them to normal scores
    lag_p: float
    path_distance: float  # largest distance of the count from its expectation, over sqrt(n)
    path_p: float  # of that distance, for a Poisson process given its total


def residuals(compensated: np.ndarray, total: float) -> Residuals:
    """``compensated``: expected count up to each event; ``total``: up to the end of the window."""
    n = len(compensated)
    steps = np.diff(compensated)
    uniform = -np.expm1(-steps)
    steps_test = kstest(uniform, "uniform")
    scores = norm.ppf(np.clip(uniform, 1e-12, 1 - 1e-12))
    lag = float(np.corrcoef(scores[:-1], scores[1:])[0, 1])
    path = kstest(compensated / total, "uniform")
    return Residuals(
        n=n,
        step_mean=float(steps.mean()),
        ks_distance=float(steps_test.statistic),
        ks_p=float(steps_test.pvalue),
        lag_correlation=lag,
        lag_p=float(2 * norm.sf(abs(lag) * np.sqrt(len(scores) - 1))),
        path_distance=float(path.statistic * np.sqrt(n)),
        path_p=float(path.pvalue),
    )
