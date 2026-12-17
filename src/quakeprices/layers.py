"""A parametric layer on the largest magnitude, under the physical chances and after a risk load.

The contract is invented, to show how the daily forecast extends to a catastrophe bond. Its trigger
is the largest magnitude anywhere on Earth. Real parametric bonds use a magnitude inside a box, at a
limited depth, or ground motion at stations, because a worldwide trigger hedges nobody's loss.

Wang's transform turns a chance ``p`` of reaching a level into ``Q(Phi^-1(p) + lambda)``. ``Q`` is
the normal law (Wang 2000) or Student's t (Wang 2004). ``lambda`` is a price of risk fitted to
market spreads by others; nothing here estimates it. The fits use chances per year, so it is
applied to the chance of each year given that the level was not reached before, and not to the
chance over the whole term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t

from .etas import Params
from .forecast import below, solve
from .magnitudes import MagnitudeLaw

YEAR = 365.25


@dataclass(frozen=True)
class Load:
    """A price of risk with its law: normal if ``freedom`` is None, otherwise Student's t."""

    price: float
    freedom: int | None = None

    def apply(self, chance: np.ndarray) -> np.ndarray:
        shifted = norm.ppf(chance) + self.price
        result: np.ndarray = (
            norm.cdf(shifted) if self.freedom is None else t.cdf(shifted, self.freedom)
        )
        return result


def reached(
    params: Params, law: MagnitudeLaw, state: np.ndarray, levels: np.ndarray, years: int,
    points: int = 400,
) -> np.ndarray:  # fmt: skip
    """P(level reached within 1, 2, ... years), years x levels (tenths), from one known history."""
    factors = below(law, levels)
    rows = [
        -np.expm1(solve(params, law, YEAR * n, factors, points).log_none(state[None])[0])
        for n in range(1, years + 1)
    ]
    return np.array(rows)


def loaded(chance: np.ndarray, load: Load) -> np.ndarray:
    """The same table after the load, which acts on each year's chance given no hit before."""
    still = np.vstack([np.ones(chance.shape[1]), 1 - chance])
    each = 1 - still[1:] / still[:-1]
    result: np.ndarray = 1 - np.cumprod(1 - load.apply(each), axis=0)
    return result


def expected_loss(chance: np.ndarray) -> np.ndarray:
    """Share of principal lost by the end of each year.

    The columns are the levels at which equal steps of the principal are lost, so the mean loss is
    the mean of their chances.
    """
    result: np.ndarray = chance.mean(axis=1)
    return result


def par_spread(chance: np.ndarray) -> float:
    """Yearly spread at which the bond is worth its principal.

    The collateral earns the riskless rate for the investor, so only the spread and the loss need to
    balance. The spread is paid on the principal left at the start of each year, and both
    sides are added without discounting.
    """
    lost = expected_loss(chance)
    left = 1 - np.append(0.0, lost[:-1])
    return float(lost[-1] / left.sum())
