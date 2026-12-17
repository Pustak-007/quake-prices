"""Magnitude laws for catalogues rounded to 0.1: plain and tapered Gutenberg-Richter.

A catalogue magnitude ``m`` stands for the interval [m - 0.05, m + 0.05). Both laws are therefore
fitted by the probability of that interval, not by a density at a rounded value. With the density
(Aki's formula without a correction) b comes out too high, by about ``b**2 * ln(10) * 0.05``.

Everything here is conditional on being at or above ``low``, the smallest complete bin. Its lower
edge, ``low - 0.05``, is where the laws start.

Tapered law (Kagan 2002, GJI 148): with seismic moment ``M = 10**(1.5 m + 9.05)`` N m,

    P(moment > M) = (Mt / M)**beta * exp((Mt - M) / Mc),   beta = 2 b / 3.

The corner moment ``Mc`` bends the tail down; ``Mc`` to infinity is the plain law.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

WIDTH = 0.1
LN10 = float(np.log(10))


class MagnitudeLaw(Protocol):
    @property
    def low(self) -> float: ...

    def survival(self, edge: np.ndarray) -> np.ndarray:
        """P(true magnitude >= edge), for edges at or above ``low - 0.05``."""
        ...


@dataclass(frozen=True)
class Plain:
    b: float
    low: float

    def survival(self, edge: np.ndarray) -> np.ndarray:
        x = np.maximum(np.asarray(edge, dtype=float) - (self.low - WIDTH / 2), 0)
        result: np.ndarray = np.exp(-self.b * LN10 * x)
        return result


@dataclass(frozen=True)
class Tapered:
    b: float
    corner: float  # magnitude
    low: float

    def survival(self, edge: np.ndarray) -> np.ndarray:
        start = self.low - WIDTH / 2
        m = np.maximum(np.asarray(edge, dtype=float), start)
        taper = 10 ** (1.5 * (start - self.corner)) - 10 ** (1.5 * (m - self.corner))
        result: np.ndarray = np.exp(-self.b * LN10 * (m - start) + taper)
        return result


@dataclass(frozen=True)
class Empirical:
    """Observed shares per bin below ``join``, and a plain law above it.

    The catalogue is not one straight Gutenberg-Richter line from 5.0 up: small events carry
    body-wave and large ones moment magnitudes. This law takes the counts as they are where there
    are many, and uses a law only where there are few.
    """

    low: float
    join: float
    shares: tuple[float, ...]  # survival at the lower edges of the bins from ``low`` to ``join``
    tail_b: float

    def survival(self, edge: np.ndarray) -> np.ndarray:
        start = self.low - WIDTH / 2
        m = np.maximum(np.asarray(edge, dtype=float), start)
        edges = start + WIDTH * np.arange(len(self.shares))
        inside = np.interp(m, edges, np.log(self.shares))
        result: np.ndarray = np.exp(inside - self.tail_b * LN10 * np.maximum(m - edges[-1], 0))
        return result


def fit_empirical(counts: np.ndarray, low: float, join: float = 6.5) -> Empirical:
    cut = round((join - low) / WIDTH)
    tail = fit_plain(counts[cut:], join)
    above = np.cumsum(counts[::-1])[::-1] / counts.sum()
    return Empirical(low, join, tuple(above[: cut + 1].tolist()), tail.law.b)


def at_least(law: MagnitudeLaw, strike: np.ndarray) -> np.ndarray:
    """P(magnitude shown with one decimal >= strike): the strike's bin starts 0.05 lower."""
    return law.survival(np.asarray(strike) - WIDTH / 2)


def histogram(bins: np.ndarray, low: float) -> np.ndarray:
    """Counts per 0.1 from ``low`` up. ``bins`` are magnitudes in whole tenths."""
    index = np.asarray(bins) - round(low * 10)
    if len(index) == 0 or index.min() < 0:
        raise ValueError("no events, or events below the smallest complete magnitude")
    return np.bincount(index)


def log_likelihood(law: MagnitudeLaw, counts: np.ndarray) -> float:
    edges = law.low - WIDTH / 2 + WIDTH * np.arange(len(counts) + 1)
    mass = -np.diff(law.survival(edges))
    used = counts > 0
    if np.any(mass[used] <= 0):
        return -np.inf
    return float(counts[used] @ np.log(mass[used]))


@dataclass(frozen=True)
class PlainFit:
    law: Plain
    b_error: float  # standard error from the curvature of the likelihood
    log_likelihood: float
    n: int


def fit_plain(counts: np.ndarray, low: float) -> PlainFit:
    """Exact maximum likelihood. Binned exponential magnitudes are geometric, so it is closed form.

    With q = 10**(-0.1 b) the chance of one more bin, the estimate is mean / (1 + mean) for the mean
    bin index (Bender 1983; Tinti and Mulargia 1987).
    """
    n = int(counts.sum())
    mean = float(counts @ np.arange(len(counts))) / n
    if mean == 0:
        raise ValueError("all events are in the lowest bin; b has no finite estimate")
    q = mean / (1 + mean)
    b = -np.log10(q) / WIDTH
    error = (1 - q) / (np.sqrt(n * q) * LN10 * WIDTH)
    law = Plain(float(b), low)
    return PlainFit(law, float(error), log_likelihood(law, counts), n)


def aki_density_b(mag: np.ndarray, low: float) -> float:
    """Aki's formula with no regard for rounding, kept to show the size of the error it makes."""
    return float(1 / (LN10 * (np.mean(mag) - low)))


@dataclass(frozen=True)
class TaperedFit:
    law: Tapered
    log_likelihood: float
    n: int
    ratio: float  # 2 (log-likelihood - plain)
    p_value: float  # of the plain law, see fit_tapered


def _best_b(counts: np.ndarray, low: float, corner: float) -> tuple[float, float]:
    """The best b for a given corner, and its log-likelihood."""
    plain = fit_plain(counts, low).law.b  # a taper can only take over part of the decay

    def loss(b: float) -> float:
        return -log_likelihood(Tapered(b, corner, low), counts)

    found = minimize_scalar(
        loss, bounds=(1e-3, 1.01 * plain), method="bounded", options={"xatol": 1e-8}
    )
    return float(found.x), -float(found.fun)


def fit_tapered(counts: np.ndarray, low: float) -> TaperedFit:
    """Maximum likelihood over b and the corner magnitude.

    The plain law is the edge of this family (corner at infinity), so twice the gain in
    log-likelihood is, under the plain law, half the time zero and otherwise chi-squared with one
    degree of freedom. That is the p-value given.
    """

    def loss(corner: float) -> float:
        return -_best_b(counts, low, corner)[1]

    top = low + WIDTH * (len(counts) - 1)
    grid = np.arange(max(low + 1, top - 2), 11.01, 0.1)
    values = [loss(c) for c in grid]
    k = int(np.argmin(values))
    bounds = (grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)])
    found = minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 1e-5})
    corner = float(found.x)
    b, value = _best_b(counts, low, corner)
    ratio = max(0.0, 2 * (value - fit_plain(counts, low).log_likelihood))
    return TaperedFit(
        Tapered(b, corner, low), value, int(counts.sum()), ratio, float(chi2.sf(ratio, 1) / 2)
    )


def corner_interval(counts: np.ndarray, low: float, level: float = 0.95) -> tuple[float, float]:
    """Profile-likelihood interval of the corner magnitude. The upper end can be infinite."""
    fit = fit_tapered(counts, low)
    drop = float(chi2.ppf(level, 1)) / 2

    def above(corner: float) -> float:
        return _best_b(counts, low, corner)[1] - (fit.log_likelihood - drop)

    lower = brentq(above, low + 0.5, fit.law.corner, xtol=1e-4)
    far = 12.0
    upper = np.inf if above(far) > 0 else brentq(above, fit.law.corner, far, xtol=1e-4)
    return float(lower), float(upper)


def sample(law: MagnitudeLaw, n: int, rng: np.random.Generator) -> np.ndarray:
    """Magnitudes in whole tenths, drawn by inverting the survival function bin by bin."""
    start = round(law.low * 10)
    edges = (start + np.arange(110 - start)) / 10 - WIDTH / 2
    survival = law.survival(edges)  # survival[k] = P(bin >= start + k)
    u = rng.random(n)
    return start - 1 + np.searchsorted(-survival, -u, side="right")
