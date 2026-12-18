"""The chance that a UTC day reaches each strike, as the model could state it during that day.

Part B gives the model only events whose origin is at least ``DELAY`` before the moment, because the
catalogue needs time to publish them. The forecast window runs from the later of that cut and the
start of the day to the end of the day:

- At 00:00 the cut lies in the day before. Its last hour holds no known event and is treated as
  empty, which can only lower the chance: unseen events of that hour could have aftershocks.
- Later in the day the window starts at the cut, so the unseen hour inside the day is forecast, and
  the largest known event of the day so far decides the strikes it has reached. Those are flagged:
  their chance is 1 and they carry no forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .daily import LOW, STRIKES, Model
from .forecast import Window, below, solve, states
from .score import Mean, bootstrap_means

DELAY = 1 / 24  # days between an event's origin and the first moment it may be used


@dataclass
class Forecaster:
    """Solves the window equation once per window length and reuses it."""

    model: Model
    windows: dict[int, Window] = field(default_factory=dict)

    def window(self, length: float) -> Window:
        key = round(length * 86400)  # whole seconds, so equal lengths share one solution
        if key not in self.windows:
            factors = below(self.model.law, STRIKES)
            self.windows[key] = solve(self.model.params, self.model.law, key / 86400, factors)
        return self.windows[key]

    def chance(
        self, time: np.ndarray, tenth: np.ndarray, start_of_day: float, moment: float,
        delay: float = DELAY,
    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Chance per strike that the day reaches it, and which strikes known events reached.

        ``time`` ascending, in days; ``tenth`` magnitudes in tenths, M5.0 or more.
        """
        if not start_of_day <= moment < start_of_day + 1:
            raise ValueError("the moment must lie in the day")
        cut = moment - delay
        seen = time < cut
        time, tenth = time[seen], tenth[seen]
        start = max(cut, start_of_day)
        window = self.window(start_of_day + 1 - start)
        state = states(self.model.params, time, tenth / 10 - LOW, np.array([start]))
        none = np.exp(window.log_none(state))[0]
        largest = tenth[time >= start_of_day].max(initial=0)
        reached = largest >= STRIKES
        return np.where(reached, 1.0, 1 - none), reached


def ratio_interval(
    values: np.ndarray, counted: np.ndarray, block: float, draws: int = 10_000, seed: int = 0,
    level: float = 0.95,
) -> Mean:  # fmt: skip
    """Mean of ``values`` over the days where ``counted``, with a bootstrap of all days.

    Days without a value stay in the resampled series as gaps; see ``pooled_interval``.
    """
    counted = counted.astype(bool)
    return pooled_interval(
        np.where(counted, values, 0.0), counted.astype(float), block, draws, seed, level
    )


def pooled_interval(
    total: np.ndarray, count: np.ndarray, block: float, draws: int = 10_000, seed: int = 0,
    level: float = 0.95,
) -> Mean:  # fmt: skip
    """Sum of ``total`` over the sum of ``count`` (per day), with a bootstrap of all days.

    Days are resampled as in ``mean_interval``; each draw divides the resampled sum of the totals by
    the resampled sum of the counts.
    """
    if count.sum() <= 0:
        raise ValueError("nothing counted")
    pair = np.stack([total, count], axis=1).astype(float)
    means = bootstrap_means(pair, block, draws, np.random.default_rng(seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = means[:, 0] / means[:, 1]
    low, high = np.nanquantile(ratio, [0.5 - level / 2, 0.5 + level / 2])
    return Mean(float(total.sum() / count.sum()), float(low), float(high))
