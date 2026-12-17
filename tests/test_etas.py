"""The fast likelihood against a slow, obvious one, closed forms and finite differences."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad

from quakeprices.etas import (
    Data,
    Params,
    compensator,
    kernel,
    kernel_error,
    kernel_integral,
    log_likelihood,
    rates_at_events,
)

TYPICAL = Params(mu=0.5, a=0.3, alpha=1.8, c=0.02, p=1.15)


def slow_rate(q: Params, data: Data, t: float) -> float:
    total = q.mu
    for s, x in zip(data.time, data.excess, strict=True):
        if s < t:
            total += (
                q.a * math.exp(q.alpha * x) * (q.p - 1) * q.c ** (q.p - 1) * (t - s + q.c) ** -q.p
            )
    return total


def slow_integral(q: Params, data: Data, start: float, end: float) -> float:
    total = q.mu * (end - start)
    for s, x in zip(data.time, data.excess, strict=True):
        if s < end:
            part = quad(
                lambda u, s=s: (u - s + q.c) ** -q.p, max(s, start), end, epsabs=0, limit=500
            )
            total += q.a * math.exp(q.alpha * x) * (q.p - 1) * q.c ** (q.p - 1) * part[0]
    return total


def slow_log_likelihood(q: Params, data: Data) -> float:
    inside = [t for t in data.time if t >= data.start]
    logs = sum(math.log(slow_rate(q, data, t)) for t in inside)
    return logs - slow_integral(q, data, data.start, data.end)


def random_data(seed: int, n: int = 60, start: float = 10.0, end: float = 100.0) -> Data:
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0, end, n))
    time[n // 2 + 1] = time[n // 2]  # two events at the same moment
    return Data(time, rng.exponential(0.45, n).round(1), start, end)


@pytest.mark.parametrize("seed", range(5))
def test_fast_likelihood_equals_the_slow_one(seed: int) -> None:
    data = random_data(seed)
    assert log_likelihood(TYPICAL, data)[0] == pytest.approx(
        slow_log_likelihood(TYPICAL, data), rel=1e-8
    )


@settings(max_examples=40, deadline=None)
@given(
    mu=st.floats(0.01, 10), a=st.floats(0.001, 2), alpha=st.floats(0, 3),
    log_c=st.floats(-4, 0), p=st.floats(1.01, 2.5), seed=st.integers(0, 10**6),
)  # fmt: skip
def test_gradient_equals_finite_differences(
    mu: float, a: float, alpha: float, log_c: float, p: float, seed: int
) -> None:
    at = np.array([mu, a, alpha, 10**log_c, p])
    data = random_data(seed, 40)
    value, gradient = log_likelihood(Params(*at), data)
    for i in range(5):
        step = 1e-5 * max(at[i], 1e-2) if i != 4 else 1e-5 * (p - 1)
        if i == 2:
            step = 1e-5
        up, down = at.copy(), at.copy()
        up[i] += step
        down[i] -= step
        slope = (log_likelihood(Params(*up), data)[0] - log_likelihood(Params(*down), data)[0]) / (
            2 * step
        )
        noise = 1e-13 * max(abs(value), 1) / step * 10
        assert gradient[i] == pytest.approx(slope, rel=1e-5, abs=noise + 1e-6), i


def test_sum_of_exponentials_is_the_power_law_over_fifty_years() -> None:
    for c in (1e-4, 1e-2, 1.0):
        for p in (1.001, 1.1, 1.5, 3.0):
            assert kernel_error(c, p, 20_000) < (1e-7 if p > 2 else 1e-8), (c, p)


def test_kernel_integral_is_the_integral_of_the_kernel() -> None:
    for t in (0.0, 1e-4, 0.3, 50.0):
        by_hand = quad(kernel, 0, t, args=(0.02, 1.2), epsabs=0, limit=200, points=[min(t, 0.02)])[
            0
        ]
        assert kernel_integral(np.array(t), 0.02, 1.2) == pytest.approx(by_hand, rel=1e-9)


def test_no_triggering_is_a_poisson_process() -> None:
    data = random_data(7)
    n = int(np.sum(data.time >= data.start))
    value, gradient = log_likelihood(Params(0.8, 0.0, 1.0, 0.1, 1.2), data)
    assert value == pytest.approx(n * math.log(0.8) - 0.8 * 90, rel=1e-13)
    assert gradient[0] == pytest.approx(n / 0.8 - 90, rel=1e-12)


def test_one_event_and_no_event() -> None:
    q = Params(0.1, 0.5, 2.0, 0.05, 1.3)
    none = Data(np.zeros(0), np.zeros(0), 0.0, 10.0)
    assert log_likelihood(q, none)[0] == pytest.approx(-1.0)
    one = Data(np.array([4.0]), np.array([1.5]), 0.0, 10.0)
    triggered = 0.5 * math.exp(3.0) * (1 - (1 + 6 / 0.05) ** -0.3)
    assert log_likelihood(q, one)[0] == pytest.approx(math.log(0.1) - 1.0 - triggered, rel=1e-12)


def test_earlier_events_excite_but_are_not_scored() -> None:
    q = TYPICAL
    data = Data(np.array([1.0, 12.0]), np.array([3.0, 0.0]), 10.0, 20.0)
    assert len(rates_at_events(q, data)) == 1
    assert rates_at_events(q, data)[0] == pytest.approx(slow_rate(q, data, 12.0), rel=1e-8)
    assert rates_at_events(q, data)[0] > q.mu


def test_the_future_does_not_change_a_rate() -> None:
    full = random_data(11)
    cut = Data(full.time[:40], full.excess[:40], full.start, full.end)
    n = len(rates_at_events(TYPICAL, cut))
    assert rates_at_events(TYPICAL, full)[:n] == pytest.approx(rates_at_events(TYPICAL, cut), rel=0)


def test_compensator_is_the_integral_of_the_rate() -> None:
    data = random_data(5, 25)
    fast = compensator(TYPICAL, data)
    for value, t in zip(fast, data.time[data.first :], strict=True):
        assert value == pytest.approx(slow_integral(TYPICAL, data, data.start, t), rel=1e-7)


def test_bad_data_are_refused() -> None:
    with pytest.raises(ValueError, match="ascend"):
        Data(np.array([2.0, 1.0]), np.zeros(2), 0, 3)
    with pytest.raises(ValueError, match="window"):
        Data(np.array([1.0, 4.0]), np.zeros(2), 0, 3)
    with pytest.raises(ValueError, match="threshold"):
        Data(np.array([1.0]), np.array([-0.1]), 0, 3)
