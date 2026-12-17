"""Daily forecasts of the largest magnitude: the chosen ETAS model and three plain baselines.

Every function takes the whole catalogue and a moment, and uses only events before that moment. The
tests change everything after it and ask for the same bits.

Forecasts are arrays of P(no event of the day reaches the strike), one row per day and one column
per strike. Magnitudes and strikes are in tenths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import day
from .etas import Data, Params
from .fit import Fit, fit
from .forecast import below, count_distribution, poisson_none, solve, states
from .magnitudes import Empirical, fit_empirical, histogram

STRIKES = np.arange(52, 71, 2)  # the daily ladder: 5.2, 5.4, ..., 7.0
LOW = 5.0
FIT_START = day("2000-01-01")  # both chosen on 2011 to 2015, see docs/evaluation-rule.md
LAW_START = day("2005-01-01")


@dataclass(frozen=True)
class Model:
    params: Params
    law: Empirical
    rate: float  # events per day in the fit window, for the plain Poisson forecast
    fit: Fit


def fit_before(time: np.ndarray, tenth: np.ndarray, cut: float) -> Model:
    past = time < cut
    time, tenth = time[past], tenth[past]
    found = fit(Data(time, tenth / 10 - LOW, FIT_START, cut))
    law = fit_empirical(histogram(tenth[time >= LAW_START], LOW), LOW)
    return Model(found.params, law, found.events / (cut - FIT_START), found)


def etas(
    model: Model, time: np.ndarray, tenth: np.ndarray, moments: np.ndarray, length: float = 1.0
) -> np.ndarray:
    window = solve(model.params, model.law, length, below(model.law, STRIKES))
    result: np.ndarray = np.exp(
        window.log_none(states(model.params, time, tenth / 10 - LOW, moments))
    )
    return result


def recent_rate(time: np.ndarray, moments: np.ndarray, days: float = 365.0) -> np.ndarray:
    """Events per day over the ``days`` before each moment."""
    count = np.searchsorted(time, moments) - np.searchsorted(time, moments - days)
    result: np.ndarray = count / days
    return result


def poisson(model: Model, rates: np.ndarray, length: float = 1.0) -> np.ndarray:
    return poisson_none(model.law, rates * length, STRIKES)


def shares(largest: np.ndarray) -> np.ndarray:
    """Share of past days whose largest magnitude stayed below each strike."""
    result: np.ndarray = (largest[:, None] < STRIKES).mean(axis=0)
    return result


def count_chances(
    model: Model, time: np.ndarray, tenth: np.ndarray, moments: np.ndarray, size: int
) -> np.ndarray:
    """Distribution of the total number of events over the days that start at ``moments``."""
    state = states(model.params, time, tenth / 10 - LOW, moments).sum(axis=0)
    return count_distribution(model.params, model.law, 1.0, state, len(moments), size)
