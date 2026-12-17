"""Temporal ETAS model (Ogata 1988): likelihood and gradient in time proportional to n.

The rate of events at or above the threshold ``m0`` is

    rate(t) = mu + sum over t_i < t of  K * exp(alpha (m_i - m0)) * (t - t_i + c)**(-p).

The kernel is not normalised to integrate to one. That form needs p > 1, and for the global
catalogue the maximum then sits on the edge p = 1, where errors and intervals mean nothing. In this
form any p > 0 is allowed. For p <= 1 an event has infinitely many aftershocks in infinite time, so
such a fit is a description of the years it was fitted to and of forecasts over a stated horizon,
not a stationary process.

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
from scipy.special import digamma, exprel, gammaln

STEP = 0.4  # spacing of the decay rates in log scale; see kernel_error
FASTEST = 1e7  # per day
SLOWEST = 1e-16


@dataclass(frozen=True)
class Params:
    mu: float  # background events per day
    k: float  # aftershock rate, events * day**(p - 1), of an event at the threshold
    alpha: float  # growth of that number per magnitude unit (natural log)
    c: float  # days
    p: float

    def array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)


NAMES = ("mu", "k", "alpha", "c", "p")


def decay_rates() -> np.ndarray:
    return np.exp(np.arange(np.log(SLOWEST), np.log(FASTEST), STEP))


def kernel_weights(c: float, p: float, rates: np.ndarray) -> np.ndarray:
    """Weights w with (t + c)**(-p) = sum of w * exp(-rate * t)."""
    result: np.ndarray = np.exp(p * np.log(rates) - rates * c - gammaln(p) + np.log(STEP))
    return result


def kernel(t: np.ndarray, c: float, p: float) -> np.ndarray:
    result: np.ndarray = (np.asarray(t) + c) ** (-p)
    return result


def kernel_integral(t: np.ndarray, c: float, p: float) -> np.ndarray:
    """Integral of the kernel from 0 to ``t``; smooth through p = 1, where it is a logarithm."""
    log = np.log1p(np.asarray(t) / c)
    result: np.ndarray = c ** (1 - p) * log * exprel((1 - p) * log)
    return result


def kernel_wait(integral: np.ndarray, c: float, p: float) -> np.ndarray:
    """The wait at which ``kernel_integral`` reaches a value: its inverse."""
    scaled = np.asarray(integral) * c ** (p - 1)
    x = (1 - p) * scaled
    log = scaled * np.where(np.abs(x) < 1e-12, 1.0, np.log1p(x) / np.where(x == 0, 1.0, x))
    result: np.ndarray = c * np.expm1(log)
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
    return params.mu + params.k * _triggered(params, data)[:, 0]


def _triggered(params: Params, data: Data) -> np.ndarray:
    """Columns: the sum over past events without its factor k, and its slopes in alpha, c, p."""
    c, p = params.c, params.p
    rates = decay_rates()
    w = kernel_weights(c, p, rates)
    dw_c = -w * rates
    dw_p = w * (np.log(rates) - digamma(p))
    out = np.zeros((len(data.time) - data.first, 4))
    boost = np.exp(params.alpha * data.excess)
    _sums(data.time, boost, data.excess, data.first, rates, w, dw_c, dw_p, out)
    return out


def _integral_by_p(t: np.ndarray, c: float, p: float) -> np.ndarray:
    """d(kernel_integral) / dp. The closed form loses its digits near p = 1; a series does not."""
    log = np.log1p(t / c)
    x = (1 - p) * log
    near = np.abs(x) < 1e-2
    safe = np.where(near, 1.0, x)
    # derivative of exprel(x) = (exp(x) - 1) / x
    slope = np.where(
        near,
        1 / 2 + x / 3 + x**2 / 8 + x**3 / 30 + x**4 / 144,
        (np.exp(safe) * (safe - 1) + 1) / safe**2,
    )
    result: np.ndarray = -np.log(c) * kernel_integral(t, c, p) - c ** (1 - p) * log**2 * slope
    return result


def _integral_terms(params: Params, data: Data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per event, the kernel's integral over the window, and derivatives (c, p)."""
    c, p = params.c, params.p
    late = data.end - data.time
    early = np.maximum(data.start - data.time, 0)
    inside = kernel_integral(late, c, p) - kernel_integral(early, c, p)
    d_c = kernel(late, c, p) - kernel(early, c, p)  # the integral depends on c as on its ends
    d_p = _integral_by_p(late, c, p) - _integral_by_p(early, c, p)
    return inside, d_c, d_p


def log_likelihood(params: Params, data: Data) -> tuple[float, np.ndarray]:
    """Log-likelihood of the event times in [start, end), and its gradient in NAMES order."""
    sums = _triggered(params, data)
    rate = params.mu + params.k * sums[:, 0]
    boost = np.exp(params.alpha * data.excess)
    inside, d_c, d_p = _integral_terms(params, data)
    length = data.end - data.start
    expected = float(boost @ inside)
    value = float(np.log(rate).sum()) - params.mu * length - params.k * expected
    inverse = 1 / rate
    gradient = np.array(
        [
            inverse.sum() - length,
            inverse @ sums[:, 0] - expected,
            params.k * (inverse @ sums[:, 1] - (boost * data.excess) @ inside),
            params.k * (inverse @ sums[:, 2] - boost @ d_c),
            params.k * (inverse @ sums[:, 3] - boost @ d_p),
        ]
    )
    return value, gradient


def compensator(params: Params, data: Data) -> tuple[np.ndarray, float]:
    """Expected number of events from ``start`` to each event of the window, and to its end.

    Between two events every running sum fades by itself, so its integral is closed form too and the
    whole path costs no more than one likelihood.
    """
    rates = decay_rates()
    w = params.k * kernel_weights(params.c, params.p, rates)
    boost = np.exp(params.alpha * data.excess)
    path = _path(np.append(data.time, data.end), np.append(boost, 0.0), data.start, rates, w)
    moments = np.append(data.time[data.first :], data.end)
    total = params.mu * (moments - data.start) + path[data.first :]
    return total[:-1], float(total[-1])


@njit(cache=True)
def _path(time, boost, start, rates, w):  # type: ignore[no-untyped-def]
    """Triggered part of the compensator at each time; zero before ``start``."""
    k = len(rates)
    state = np.zeros(k)
    out = np.zeros(len(time))
    total = 0.0
    now = time[0]
    for e in range(len(time)):
        # Cross the start of the window in two steps, and count only the second.
        for stop, counts in ((min(max(start, now), time[e]), now >= start), (time[e], True)):
            wait = stop - now
            if wait > 0:
                gained = 0.0
                for j in range(k):
                    fade = np.expm1(-rates[j] * wait)  # minus the share that dies
                    gained -= w[j] * state[j] * fade / rates[j]
                    state[j] += state[j] * fade
                if counts and stop > start:
                    total += gained
                now = stop
        out[e] = total
        for j in range(k):
            state[j] += boost[e]
    return out
