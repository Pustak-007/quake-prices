"""Maximum likelihood for the ETAS model, with standard errors.

The search runs over log(mu), log(k), alpha, log(c) and p, which keeps every parameter in its
range. Standard errors come from the inverse of the observed information in those coordinates, and
intervals are built there and mapped back, so an interval for c cannot go below zero. They hold if
the model is true; they say nothing about the error of the model itself.

A parameter that ends on the edge of its range has no such error. It is then held fixed, its own
error is not a number, and the others are conditional on it. This happens: with no background left
(mu = 0) the long memory of the aftershocks explains every event.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from .etas import Data, Params, kernel_error, log_likelihood

START = Params(mu=1.0, k=0.03, alpha=1.5, c=0.02, p=1.1)
BOUNDS = [(-12.0, 8.0), (-14.0, 4.0), (0.0, 6.0), (-10.0, 4.0), (0.7, 4.0)]
# The likelihood is flat towards mu = 0 in log scale, so the search stops a little before the edge.
EDGE = (0.2, 0.2, 1e-6, 0.2, 1e-6)


def to_free(params: Params) -> np.ndarray:
    q = params
    return np.array([np.log(q.mu), np.log(q.k), q.alpha, np.log(q.c), q.p])


def from_free(x: np.ndarray) -> Params:
    mu, k, c = np.exp(x[0]), np.exp(x[1]), np.exp(x[3])
    return Params(float(mu), float(k), float(x[2]), float(c), float(x[4]))


def scale(params: Params) -> np.ndarray:
    """d(parameter) / d(free coordinate)."""
    return np.array([params.mu, params.k, 1.0, params.c, 1.0])


@dataclass(frozen=True)
class Fit:
    params: Params
    covariance: np.ndarray  # of the free coordinates
    log_likelihood: float
    gradient: np.ndarray  # at the solution, free coordinates; zero at a true maximum
    events: int
    at_bound: tuple[int, ...]  # positions in NAMES
    kernel_error: float

    def interval(self, level: float = 0.95) -> tuple[Params, Params]:
        half = norm.ppf(0.5 + level / 2) * np.sqrt(np.diag(self.covariance))
        x = to_free(self.params)
        return from_free(x - half), from_free(x + half)

    def errors(self) -> np.ndarray:
        result: np.ndarray = np.sqrt(np.diag(self.covariance)) * scale(self.params)
        return result


def fit(data: Data, start: Params | None = None) -> Fit:
    n = len(data.time) - data.first
    if n < 10:
        raise ValueError("too few events to fit five parameters")
    begin = start or Params(0.5 * n / (data.end - data.start), *START.array()[1:])

    def loss(x: np.ndarray) -> tuple[float, np.ndarray]:
        params = from_free(x)
        value, gradient = log_likelihood(params, data)
        return -value / n, -gradient * scale(params) / n

    found = minimize(
        loss, to_free(begin), jac=True, method="L-BFGS-B", bounds=BOUNDS,
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-8},
    )  # fmt: skip
    x = found.x
    hessian = np.empty((5, 5))
    step = 1e-4
    for i in range(5):
        shift = np.eye(5)[i] * step
        hessian[i] = (loss(x + shift)[1] - loss(x - shift)[1]) / (2 * step) * n
    hessian = (hessian + hessian.T) / 2
    value, gradient = loss(x)
    params = from_free(x)
    edge = tuple(i for i, (lo, hi) in enumerate(BOUNDS) if min(x[i] - lo, hi - x[i]) < EDGE[i])
    inside = [i for i in range(5) if i not in edge]
    block = np.ix_(inside, inside)
    covariance = np.full((5, 5), np.nan)
    if np.linalg.eigvalsh(hessian[block])[0] > 0:  # otherwise not a maximum: no honest error
        covariance[block] = np.linalg.inv(hessian[block])
    longest = data.end - (data.time[0] if len(data.time) else data.start)
    return Fit(
        params, covariance, -value * n, -gradient * n, n, edge,
        kernel_error(params.c, params.p, longest),
    )  # fmt: skip
