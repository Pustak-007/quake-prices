"""The forecast against closed forms, direct quadrature of its definition, and simulation."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from quakeprices.etas import Params, decay_rates, kernel_integral
from quakeprices.forecast import (
    below,
    bins,
    count_distribution,
    poisson_none,
    solve,
    states,
    step_weights,
)
from quakeprices.magnitudes import Plain, Tapered, at_least, sample
from quakeprices.simulate import simulate

LAW = Tapered(1.07, 8.8, 5.0)
STRIKES = np.arange(52, 71, 2)
LIVELY = Params(mu=0.5, k=0.032, alpha=1.42, c=0.013, p=0.995)


def past(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ten years of small events and two large shocks, the last one half an hour ago."""
    rng = np.random.default_rng(seed)
    time = np.sort(np.append(rng.uniform(-3650, 0, 9000), [-0.5, -0.02]))
    mag = np.full(len(time), 52)
    mag[-1], mag[np.searchsorted(time, -0.5)] = 78, 80
    return time, mag


def chance(
    q: Params, time: np.ndarray, mag: np.ndarray, t: float, length: float = 1.0
) -> np.ndarray:
    state = states(q, time, mag / 10 - 5.0, np.array([t]))
    result: np.ndarray = -np.expm1(solve(q, LAW, length, below(LAW, STRIKES)).log_none(state)[0])
    return result


def test_bins_match_the_simulator() -> None:
    tenth, mass = bins(LAW)
    assert mass.sum() == pytest.approx(1, abs=1e-14)
    draws = sample(LAW, 400_000, np.random.default_rng(1))
    seen = np.bincount(draws - 50, minlength=len(tenth))[:25] / len(draws)
    assert np.all(np.abs(seen - mass[:25]) < 5 * np.sqrt(mass[:25] / len(draws)))


@pytest.mark.parametrize("length", [0.25, 1.0, 30.0])
def test_without_triggering_it_is_poisson(length: float) -> None:
    q = Params(3.0, 0.0, 1.4, 0.01, 1.1)
    time, mag = past()
    by_hand = 1 - np.exp(-3.0 * length * at_least(LAW, STRIKES / 10))
    assert chance(q, time, mag, 0.0, length) == pytest.approx(by_hand, rel=1e-12)
    assert 1 - poisson_none(LAW, np.array([3.0 * length]), STRIKES)[0] == pytest.approx(by_hand)


def test_one_generation_by_hand() -> None:
    """With tiny k the aftershocks of aftershocks vanish: one shock, its direct aftershocks."""
    q = Params(1e-14, 1e-7, 1.4, 0.02, 1.2)
    time, mag = np.array([-0.3]), np.array([80])
    share = np.diff(kernel_integral(np.array([0.3, 1.3]), 0.02, 1.2))[0]
    by_hand = 1e-7 * math.exp(1.4 * 3) * share * at_least(LAW, STRIKES / 10)
    assert chance(q, time, mag, 0.0) == pytest.approx(by_hand, rel=1e-5)


def test_second_generation_by_quadrature() -> None:
    """The coefficient of k^2, the first place where the recursion shows, from a double integral.

    F = hit + k boost hit A(s) + k^2 [boost^2 hit (g * A)(s) - half hit^2 A(s)^2 / 2] + ...,
    with A the integral of the kernel g and * a convolution.
    """
    law, strike = Plain(1.0, 5.0), 60
    tenth, mass = bins(law)
    low = tenth < strike
    hit = float(mass[~low].sum())
    boost = float((mass * np.exp(1.0 * (tenth / 10 - 5)))[low].sum())
    half = float((mass * np.exp(2.0 * (tenth / 10 - 5)))[low].sum())

    def a(s: float) -> float:
        return float(kernel_integral(np.array(s), 0.05, 1.1))

    def second(s: float) -> float:
        twice = quad(lambda v: (v + 0.05) ** -1.1 * a(s - v), 0, s, epsrel=1e-10, limit=200)[0]
        return boost**2 * hit * twice - half * (hit * a(s)) ** 2 / 2

    def solved(k: float) -> float:
        q = Params(1.0, k, 1.0, 0.05, 1.1)
        return float(solve(q, law, 1.0, below(law, np.array([strike])), 2000).background[0])

    k = 1e-5  # a second difference in k removes the constant and the linear term exactly
    got = (solved(2 * k) - 2 * solved(k) + solved(0.0)) / (2 * k * k)
    assert got == pytest.approx(quad(second, 0, 1, epsrel=1e-7)[0], rel=1e-3)


def test_one_step_by_quadrature() -> None:
    """v is the time back from the new end of the step, where F has its new value."""
    step, rates = 0.3, np.array([1e-9, 3e-3 * 0.99, 4e-3, 1.0, 50.0])  # both sides of the series
    fade, old, new = (a[0] for a in step_weights(np.array([step]), rates))
    for j, r in enumerate(rates):
        at_old = quad(lambda v, r=r: math.exp(-r * v) * v / step, 0, step, epsrel=1e-13)[0]
        at_new = quad(lambda v, r=r: math.exp(-r * v) * (1 - v / step), 0, step, epsrel=1e-13)[0]
        assert fade[j] == pytest.approx(math.exp(-r * step), rel=1e-14)
        assert old[j] == pytest.approx(at_old, rel=1e-9)
        assert new[j] == pytest.approx(at_new, rel=1e-9)


def test_reach_weighs_the_right_end_of_the_window() -> None:
    """First order in k, on a coarse grid: fast decay rates see F near the end of the window."""
    law, k = Plain(1.0, 5.0), 1e-6
    tenth, mass = bins(law)
    low = tenth < 60
    size = float(mass[~low].sum() * (mass * np.exp(tenth / 10 - 5))[low].sum())

    def reach(k: float) -> np.ndarray:
        q = Params(1.0, k, 1.0, 0.05, 1.1)
        return solve(q, law, 1.0, below(law, np.array([60])), 100).reach[0]

    got = (reach(k) - reach(0.0)) / k
    for j in (int(np.argmin(np.abs(np.log(decay_rates() / r)))) for r in (1.0, 30.0, 300.0)):
        r = decay_rates()[j]
        slow = quad(
            lambda v, r=r: math.exp(-r * v) * float(kernel_integral(np.array(1 - v), 0.05, 1.1)),
            0, 1, epsrel=1e-10, limit=400, points=(1 / r,),
        )[0]  # fmt: skip
        assert got[j] == pytest.approx(size * slow, rel=1e-3)


def test_error_falls_with_the_square_of_the_step() -> None:
    time, mag = past()
    state = states(LIVELY, time, mag / 10 - 5.0, np.array([0.0]))
    best = solve(LIVELY, LAW, 1.0, below(LAW, STRIKES), 1600).log_none(state)[0]
    errors = [
        np.abs(solve(LIVELY, LAW, 1.0, below(LAW, STRIKES), n).log_none(state)[0] - best).max()
        for n in (50, 100, 200)
    ]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.15)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.15)
    assert errors[2] < 1e-4


def test_agrees_with_simulation() -> None:
    time, mag = past()
    rng = np.random.default_rng(11)
    n = 6000
    largest, count = np.zeros(n), np.zeros(n, int)
    for i in range(n):
        t, m = simulate(LIVELY, LAW, 0.0, 1.0, rng, (time, mag))
        largest[i], count[i] = m.max(initial=0), len(t)
    p = chance(LIVELY, time, mag, 0.0)
    seen = (largest[:, None] >= STRIKES).mean(axis=0)
    assert np.all(np.abs(seen - p) < 4 * np.sqrt(p * (1 - p) / n))
    state = states(LIVELY, time, mag / 10 - 5.0, np.array([0.0]))[0]
    exact = np.cumsum(count_distribution(LIVELY, LAW, 1.0, state, 1.0, 512))
    share = np.cumsum(np.bincount(count, minlength=60))[:60] / n
    assert np.abs(share - exact[:60]).max() < 1.95 / math.sqrt(n)  # Kolmogorov, 0.1% level


def test_count_without_triggering_is_poisson_and_adds_over_days() -> None:
    q = Params(2.0, 0.0, 1.4, 0.01, 1.1)
    nothing = np.zeros(len(decay_rates()))
    got = count_distribution(q, LAW, 0.5, nothing, 7.0, 64)
    by_hand = [math.exp(-7) * 7.0**k / math.factorial(k) for k in range(30)]
    assert got[:30] == pytest.approx(by_hand, abs=1e-12)


def test_later_events_change_nothing_bit_for_bit() -> None:
    time, mag = past()
    moments = np.array([-100.0, -0.5, -0.01])
    before = states(LIVELY, time, mag / 10 - 5.0, moments)
    for cut, row in ((-100.0, 0), (-0.5, 1), (-0.01, 2)):
        keep = time < cut
        other = np.append(time[keep], np.linspace(cut, 1, 50))  # the first one AT the moment
        loud = np.append(mag[keep], np.full(50, 95))
        after = states(LIVELY, other, loud / 10 - 5.0, moments)
        assert np.array_equal(before[row], after[row])


def test_a_row_does_not_depend_on_the_other_moments() -> None:
    time, mag = past()
    many = states(LIVELY, time, mag / 10 - 5.0, np.linspace(-50, 0, 101))
    alone = states(LIVELY, time, mag / 10 - 5.0, np.array([-25.0]))
    assert np.array_equal(many[50], alone[0])


def test_higher_strikes_and_shorter_windows_are_less_likely() -> None:
    time, mag = past()
    day, hours = chance(LIVELY, time, mag, 0.0), chance(LIVELY, time, mag, 0.0, 0.25)
    assert np.all(np.diff(day) < 0) and np.all(hours < day)


def test_wrong_input_is_refused() -> None:
    with pytest.raises(ValueError, match="ascend"):
        states(LIVELY, np.array([1.0, 0.0]), np.zeros(2), np.zeros(1))
    with pytest.raises(ValueError, match="per magnitude bin"):
        solve(LIVELY, LAW, 1.0, np.ones((1, 3)))
