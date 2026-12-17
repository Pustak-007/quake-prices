"""Temporal ETAS model (Ogata 1988): likelihood and gradient in time proportional to n.

The rate of events at or above the threshold ``m0`` is

    rate(t) = mu + sum over t_i < t of  A * exp(alpha (m_i - m0)) * g(t - t_i),
    g(t) = (p - 1) * c**(p - 1) * (t + c)**(-p),    p > 1, so that g integrates to 1.

An event of magnitude m has on average ``A exp(alpha (m - m0))`` direct aftershocks above m0 over
all time. Ogata's ``K`` is ``A (p - 1) c**(p - 1)``.

**Speed.** The sum over pairs costs n^2 / 2 powers, 4e9 for the global catalogue. The power law is
a mixture of exponentials,

    (t + c)**(-p) = 1 / Gamma(p) * integral of s**(p - 1) exp(-s (t + c)) ds,

and an exponential kernel needs only a running sum per decay rate. With s = exp(x) the integrand
is smooth and dies off at both ends, so the trapezoidal rule converges exponentially. The decay
rates are fixed, which has a second use: the running sums depend on alpha only, and the
derivatives with respect to c and p need no further sums. The gradient is that of the number
actually computed, and the error against the exact power law is bounded by ``kernel_error``.

Events at the same moment do not excite each other. Magnitudes enter as given.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from numba import njit
from scipy.special import digamma, gammaln

STEP = 0.4  # spacing of the decay rates in log scale; see kernel_error
FASTEST = 1e7  # per day
SLOWEST = 1e-13


@dataclass(frozen=True)
class Params:
    mu: float  # background events per day
    a: float  # mean number of direct aftershocks of an event at the threshold
    alpha: float  # growth of that number per magnitude unit (natural log)
    c: float  # days
    p: float

    def array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)


NAMES = ("mu", "a", "alpha", "c", "p")


def decay_rates() -> np.ndarray:
    return np.exp(np.arange(np.log(SLOWEST), np.log(FASTEST), STEP))


def kernel_weights(c: float, p: float, rates: np.ndarray) -> np.ndarray:
    """Weights w with g(t) = sum of w * exp(-rate * t)."""
    log_w = p * np.log(rates) - rates * c - gammaln(p) + np.log(STEP)
    result: np.ndarray = (p - 1) * c ** (p - 1) * np.exp(log_w)
    return result


def kernel(t: np.ndarray, c: float, p: float) -> np.ndarray:
    result: np.ndarray = (p - 1) * c ** (p - 1) * (np.asarray(t) + c) ** (-p)
    return result


def kernel_integral(t: np.ndarray, c: float, p: float) -> np.ndarray:
    """Share of the aftershocks that come within ``t`` days."""
    result: np.ndarray = -np.expm1(-(p - 1) * np.log1p(np.asarray(t) / c))
    return result


def kernel_error(c: float, p: float, longest: float) -> float:
    """Largest relative error of the sum of exponentials for waits from 0 to ``longest`` days."""
    t = np.concatenate([[0.0], np.geomspace(1e-6, longest, 4000)])
    rates = decay_rates()
    total = np.exp(-np.outer(t, rates)) @ kernel_weights(c, p, rates)
    return float(np.max(np.abs(total / kernel(t, c, p) - 1)))


@njit(cache=True)
def _sums(  # type: ignore[no-untyped-def]
    time, boost, excess, first, rates, w, dw_c, dw_p, out
):
    """For each event from ``first`` on: the triggered rate and its derivatives (alpha, c, p)."""
    k = len(rates)
    state = np.zeros(k)  # sum over past events of boost * exp(-rate * wait)
    slope = np.zeros(k)  # the same with boost * excess, the derivative with respect to alpha
    n = len(time)
    i = 0
    while i < n:
        if i > 0:
            wait = time[i] - time[i - 1]
            for j in range(k):
                fade = np.exp(-rates[j] * wait)
                state[j] *= fade
                slope[j] *= fade
        end = i  # events at the same moment are treated together
        while end < n and time[end] == time[i]:
            end += 1
        if end > first:
            r = ra = rc = rp = 0.0
            for j in range(k):
                r += w[j] * state[j]
                ra += w[j] * slope[j]
                rc += dw_c[j] * state[j]
                rp += dw_p[j] * state[j]
            for e in range(max(i, first), end):
                out[e - first, 0] = r
                out[e - first, 1] = ra
                out[e - first, 2] = rc
                out[e - first, 3] = rp
        for e in range(i, end):
            for j in range(k):
                state[j] += boost[e]
                slope[j] += boost[e] * excess[e]
        i = end


@dataclass(frozen=True)
class Data:
    """Events of the fit window [start, end) and the earlier ones that excite them."""

    time: np.ndarray  # ascending days
    excess: np.ndarray  # magnitude minus threshold
    start: float
    end: float

    def __post_init__(self) -> None:
        if len(self.time) != len(self.excess) or np.any(np.diff(self.time) < 0):
            raise ValueError("times must ascend and match the magnitudes")
        if len(self.time) and (self.time[-1] >= self.end or self.excess.min() < -1e-9):
            raise ValueError("events after the window or below the threshold")

    @property
    def first(self) -> int:
        return int(np.searchsorted(self.time, self.start, side="left"))


def rates_at_events(params: Params, data: Data) -> np.ndarray:
    return params.mu + params.a * _triggered(params, data)[:, 0]


def _triggered(params: Params, data: Data) -> np.ndarray:
    """Columns: sum of exp(alpha x) g, and its derivatives with respect to alpha, c and p."""
    c, p = params.c, params.p
    rates = decay_rates()
    w = kernel_weights(c, p, rates)
    dw_c = w * ((p - 1) / c - rates)
    dw_p = w * (1 / (p - 1) + np.log(c) + np.log(rates) - digamma(p))
    out = np.zeros((len(data.time) - data.first, 4))
    boost = np.exp(params.alpha * data.excess)
    _sums(data.time, boost, data.excess, data.first, rates, w, dw_c, dw_p, out)
    return out


def _integral_terms(params: Params, data: Data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per event, the share of its aftershocks inside the window, and derivatives (c, p)."""
    c, p = params.c, params.p
    late = data.end - data.time
    early = np.maximum(data.start - data.time, 0)
    tail_late = (1 + late / c) ** (1 - p)
    tail_early = (1 + early / c) ** (1 - p)
    share = tail_early - tail_late

    def by_c(t: np.ndarray, tail: np.ndarray) -> np.ndarray:
        result: np.ndarray = (p - 1) * tail * t / (c * (c + t))
        return result

    d_c = by_c(early, tail_early) - by_c(late, tail_late)
    d_p = tail_late * np.log1p(late / c) - tail_early * np.log1p(early / c)
    return share, d_c, d_p


def log_likelihood(params: Params, data: Data) -> tuple[float, np.ndarray]:
    """Log-likelihood of the event times in [start, end), and its gradient in NAMES order."""
    sums = _triggered(params, data)
    rate = params.mu + params.a * sums[:, 0]
    boost = np.exp(params.alpha * data.excess)
    share, d_c, d_p = _integral_terms(params, data)
    length = data.end - data.start
    expected = float(boost @ share)
    value = float(np.log(rate).sum()) - params.mu * length - params.a * expected
    inverse = 1 / rate
    gradient = np.array(
        [
            inverse.sum() - length,
            inverse @ sums[:, 0] - expected,
            params.a * (inverse @ sums[:, 1] - (boost * data.excess) @ share),
            params.a * (inverse @ sums[:, 2] - boost @ d_c),
            params.a * (inverse @ sums[:, 3] - boost @ d_p),
        ]
    )
    return value, gradient


def compensator(params: Params, data: Data) -> np.ndarray:
    """Expected number of events from ``start`` to each event of the window, by exact integrals.

    Costs n^2 / 2, in compiled code and only used once per fit.
    """
    boost = params.a * np.exp(params.alpha * data.excess)
    result: np.ndarray = _compensator(
        data.time, boost, data.start, data.first, params.mu, params.c, params.p
    )
    return result


@njit(cache=True)
def _compensator(time, boost, start, first, mu, c, p):  # type: ignore[no-untyped-def]
    n = len(time)
    out = np.empty(n - first)
    before = np.empty(n)
    for i in range(n):
        early = max(start - time[i], 0.0)
        before[i] = (1 + early / c) ** (1 - p)
    for e in range(first, n):
        total = mu * (time[e] - start)
        for i in range(e):
            total += boost[i] * (before[i] - (1 + (time[e] - time[i]) / c) ** (1 - p))
        out[e - first] = total
    return out
