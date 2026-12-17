"""The forecast on a simulated history, next to simulated days. Needs no data.

python examples/one_day.py
"""

import numpy as np

from quakeprices.etas import Params
from quakeprices.forecast import below, solve, states
from quakeprices.magnitudes import Tapered
from quakeprices.simulate import simulate

TRUTH = Params(mu=2.5, k=0.02, alpha=1.5, c=0.02, p=1.2)
LAW = Tapered(b=1.0, corner=8.8, low=5.0)
STRIKES = np.arange(52, 71, 2)  # tenths
DAYS = 5_000

rng = np.random.default_rng(1)
time, tenth = simulate(TRUTH, LAW, 0.0, 3650.0, rng)
shock = np.append(time, 3649.9), np.append(tenth, 76)  # an M7.6 a few hours before the forecast

window = solve(TRUTH, LAW, 1.0, below(LAW, STRIKES))
for name, (t, m) in {"usual day": (time, tenth), "day after an M7.6": shock}.items():
    state = states(TRUTH, t, m / 10 - LAW.low, np.array([3650.0]))
    chance = -np.expm1(window.log_none(state)[0])
    hits = np.zeros(len(STRIKES))
    for _ in range(DAYS):
        day = simulate(TRUTH, LAW, 3650.0, 3651.0, rng, history=(t, m))[1]
        hits += day.max(initial=0) >= STRIKES
    print(f"\n{name}\nstrike  forecast  share of {DAYS:,} simulated days")
    for strike, p, h in zip(STRIKES, chance, hits / DAYS, strict=True):
        print(f"{strike / 10:6.1f}  {p:8.4f}  {h:.4f}")
