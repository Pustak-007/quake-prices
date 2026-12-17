"""Chance that the largest magnitude of a coming window stays below a strike, without simulation.

Take one event with ``s`` days left to the end of the window, and let ``F(s)`` be the chance that
it or any of its descendants in those ``s`` days reaches the strike. Aftershocks are independent
Poisson processes given their parent, so with ``P(m)`` the magnitude law and ``x = m - m0``

    1 - F(s) = sum over m below the strike of  P(m) exp(-k e^(alpha x) A(s)),
    A(s)     = integral over v from 0 to s of  (v + c)^(-p) F(s - v) dv.

This is a Volterra equation: ``F(s)`` needs only ``F`` at smaller ``s``. The events that start a
family in the window come from the background and from the known history, so

    log P(nothing reaches the strike) = -mu * (integral of F over the window)
        - sum over past events i of  k e^(alpha x_i) * B_i,
    B_i = integral over v from 0 to H of  (t + v - t_i + c)^(-p) F(H - v) dv,

for a window of ``H`` days from ``t``. With the kernel as a sum of exponentials (``etas.py``) both
integrals are running sums. The history enters through one number per decay rate, and the numbers
``reach`` that multiply them do not depend on the history. So they are solved once per set of
parameters, and a forecast is then one dot product.

The same equation with other weights than ``P(m)`` on the bins below the strike gives other
functionals of a family. With ``z P(m)`` on all bins, ``1 - F`` is the generating function of the
number of events, from which ``count_distribution`` gets the whole distribution of a count.

On the grid ``F`` is taken as linear between points, and the exponentials are integrated exactly
against that. The error falls with the square of the step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import exprel

from .etas import Params, decay_rates, kernel_weights
from .magnitudes import WIDTH, MagnitudeLaw

LARGEST = 110  # tenths; the last bin of every law holds all of its remaining tail
POINTS = 200  # of the grid; see bench/forecast_check.py for the error


def bins(law: MagnitudeLaw) -> tuple[np.ndarray, np.ndarray]:
    """Magnitudes in tenths and their probabilities, which sum to one."""
    tenth = np.arange(round(law.low * 10), LARGEST)
    survival = law.survival(tenth / 10 - WIDTH / 2)
    return tenth, survival - np.append(survival[1:], 0.0)


@dataclass(frozen=True)
class Window:
    """What one set of parameters says about a window of ``length`` days, whatever the history."""

    params: Params
    length: float
    background: np.ndarray  # per row of weights: the integral of F over the window
    reach: np.ndarray  # rows x decay rates: the integral of exp(-rate v) F(length - v) dv

    def log_none(self, state: np.ndarray, days: float = 1.0) -> np.ndarray:
        """log P(nothing) for each row of ``state`` (see ``states``) and each row of weights.

        Logs of separate windows add, so the sum of the states of ``days`` windows gives the log
        of the product.
        """
        q = self.params
        w = q.k * kernel_weights(q.c, q.p, decay_rates())
        result: np.ndarray = -q.mu * days * self.background - (state * w) @ self.reach.T
        return result


def grid(length: float, c: float, points: int) -> np.ndarray:
    """Fine near zero on the scale of ``c``, where the family of a new event changes fastest."""
    s: np.ndarray = c * np.expm1(np.linspace(0, np.log1p(length / c), points + 1))
    s[0], s[-1] = 0.0, length
    return s


def step_weights(step: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What one step does to an integral of exp(-rate v) F(now - v): steps x rates.

    The integral so far fades by the first factor. The new piece is exact for F linear over the
    step: second factor times F at its old end, plus third factor times F at its new end.
    """
    x = step[:, None] * rates
    whole = exprel(-x) * step[:, None]
    small = x < 1e-3  # below it the closed form loses its digits
    safe = np.where(small, 1.0, x)
    rising = np.where(small, 0.5 - x / 6 + x**2 / 24, (1 - exprel(-safe)) / safe)
    new = rising * step[:, None]
    return np.exp(-x), whole - new, new


def solve(
    params: Params, law: MagnitudeLaw, length: float, factors: np.ndarray, points: int = POINTS
) -> Window:
    """``factors``: one row per functional, one column per bin of ``bins(law)``."""
    tenth, mass = bins(law)
    if factors.shape[1] != len(tenth):
        raise ValueError("one factor per magnitude bin is needed")
    rates = decay_rates()
    s = grid(length, params.c, points)
    fade, old, new = step_weights(np.diff(s), rates)
    f, reach = _solve(
        fade, old, new, kernel_weights(params.c, params.p, rates),
        params.k * np.exp(params.alpha * (tenth / 10 - law.low)), (factors * mass).astype(complex),
    )  # fmt: skip
    background = (f[:, 1:] + f[:, :-1]) @ np.diff(s) / 2
    if not np.iscomplexobj(factors):
        background, reach = background.real, reach.real
    return Window(params, length, background, reach)


@njit(cache=True)
def _solve(fade, old, new, w, boost, weight):  # type: ignore[no-untyped-def]
    steps, k = fade.shape
    rows, n = weight.shape
    f = np.zeros((rows, steps + 1), np.complex128)
    reach = np.zeros((rows, k), np.complex128)
    for r in range(rows):
        f[r, 0] = 1 - weight[r].sum()
        for i in range(steps):
            known, share = 0j, 0.0
            for j in range(k):
                reach[r, j] = reach[r, j] * fade[i, j] + old[i, j] * f[r, i]
                known += w[j] * reach[r, j]
                share += w[j] * new[i, j]
            value = f[r, i]
            for _ in range(200):  # the unknown value is on both sides; each round gains digits
                total = known + share * value
                after = 1 + 0j
                for m in range(n):
                    if weight[r, m] != 0:
                        after -= weight[r, m] * np.exp(-boost[m] * total)
                done = abs(after - value) < 1e-15
                value = after
                if done:
                    break
            f[r, i + 1] = value
            for j in range(k):
                reach[r, j] += new[i, j] * value
    return f, reach


def states(params: Params, time: np.ndarray, excess: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """The memory of the history at each moment: sums of e^(alpha x_i) exp(-rate (t - t_i)).

    Only events strictly before a moment enter its row. Both lists must ascend. A row is computed
    from the last event before it, so it does not depend on which other moments are asked for.
    """
    if np.any(np.diff(time) < 0) or np.any(np.diff(moments) < 0):
        raise ValueError("times must ascend")
    return _states(time, np.exp(params.alpha * excess), moments, decay_rates())


@njit(cache=True)
def _states(time, boost, moments, rates):  # type: ignore[no-untyped-def]
    k = len(rates)
    state = np.zeros(k)
    out = np.zeros((len(moments), k))
    last, e = time[0] if len(time) else 0.0, 0
    for d in range(len(moments)):
        while e < len(time) and time[e] < moments[d]:
            for j in range(k):
                state[j] = state[j] * np.exp(-rates[j] * (time[e] - last)) + boost[e]
            last = time[e]
            e += 1
        if e > 0:
            for j in range(k):
                out[d, j] = state[j] * np.exp(-rates[j] * (moments[d] - last))
    return out


def below(law: MagnitudeLaw, strikes: np.ndarray) -> np.ndarray:
    """Factors for ``solve``: one row per strike (in tenths), 1 on the bins below it."""
    result: np.ndarray = (bins(law)[0] < np.asarray(strikes)[:, None]).astype(float)
    return result


def poisson_none(law: MagnitudeLaw, events: np.ndarray, strikes: np.ndarray) -> np.ndarray:
    """P(all below) for Poisson numbers of events with the given means: rows x strikes."""
    tail = law.survival(np.asarray(strikes) / 10 - WIDTH / 2)
    result: np.ndarray = np.exp(-np.multiply.outer(np.asarray(events, dtype=float), tail))
    return result


def count_distribution(
    params: Params, law: MagnitudeLaw, length: float, state: np.ndarray, days: float, size: int,
    points: int = POINTS,
) -> np.ndarray:  # fmt: skip
    """P(total number of events = 0, 1, ..., size - 1) over ``days`` windows.

    ``state`` is the sum of the windows' states. Each window starts from its own known history, so
    given those histories the counts are added as independent ones. ``size`` must be large enough
    for the chance of more events to be negligible, because they wrap around to small numbers.
    """
    half = np.arange(size // 2 + 1)
    z = np.exp(-2j * np.pi * half / size)
    factors = np.repeat(z[:, None], len(bins(law)[0]), axis=1)
    window = solve(params, law, length, factors, points)
    result: np.ndarray = np.fft.irfft(np.exp(window.log_none(state, days)), size)
    return result
