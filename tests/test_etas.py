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
    _integral_by_p,
    compensator,
    kernel,
    kernel_error,
    kernel_integral,
    kernel_wait,
    log_likelihood,
    rates_at_events,
)

TYPICAL = Params(mu=0.5, k=0.03, alpha=1.8, c=0.02, p=1.15)
LONG_MEMORY = Params(mu=0.1, k=0.03, alpha=1.4, c=0.02, p=0.95)


def slow_rate(q: Params, data: Data, t: float) -> float:
    total = q.mu
    for s, x in zip(data.time, data.excess, strict=True):
        if s < t:
            total += q.k * math.exp(q.alpha * x) * (t - s + q.c) ** -q.p
    return total


def slow_integral(q: Params, data: Data, start: float, end: float) -> float:
    total = q.mu * (end - start)
    for s, x in zip(data.time, data.excess, strict=True):
        if s < end:
            part = quad(
                lambda u, s=s: (u - s + q.c) ** -q.p, max(s, start), end, epsabs=0, limit=500
            )
            total += q.k * math.exp(q.alpha * x) * part[0]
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


@pytest.mark.parametrize("q", [TYPICAL, LONG_MEMORY, Params(0.2, 0.05, 1.0, 0.1, 1.0)])
@pytest.mark.parametrize("seed", range(3))
def test_fast_likelihood_equals_the_slow_one(seed: int, q: Params) -> None:
    data = random_data(seed)
    assert log_likelihood(q, data)[0] == pytest.approx(slow_log_likelihood(q, data), rel=1e-8)


@settings(max_examples=40, deadline=None)
@given(
    mu=st.floats(0.01, 10), k=st.floats(0.001, 0.5), alpha=st.floats(0, 3),
    log_c=st.floats(-4, 0), p=st.floats(0.75, 2.5) | st.just(1.0), seed=st.integers(0, 10**6),
)  # fmt: skip
def test_gradient_equals_finite_differences(
    mu: float, k: float, alpha: float, log_c: float, p: float, seed: int
) -> None:
    at = np.array([mu, k, alpha, 10**log_c, p])
    data = random_data(seed, 40)
    value, gradient = log_likelihood(Params(*at), data)
    for i in range(5):
        step = 1e-5 if i in (2, 4) else 1e-5 * at[i]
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
        for p in (0.75, 1.0, 1.1, 1.5, 3.0):
            assert kernel_error(c, p, 20_000) < (1e-7 if p > 2 else 1e-8), (c, p)


@pytest.mark.parametrize("p", [0.8, 1.0, 1 + 1e-9, 1.2, 2.5])
def test_kernel_integral_and_its_inverse(p: float) -> None:
    for t in (0.0, 1e-4, 0.3, 50.0):
        by_hand = quad(kernel, 0, t, args=(0.02, p), epsabs=0, limit=200, points=[min(t, 0.02)])[0]
        integral = kernel_integral(np.array(t), 0.02, p)
        assert integral == pytest.approx(by_hand, rel=1e-9)
        assert kernel_wait(integral, 0.02, p) == pytest.approx(t, rel=1e-9)


def test_no_triggering_is_a_poisson_process() -> None:
    data = random_data(7)
    n = int(np.sum(data.time >= data.start))
    value, gradient = log_likelihood(Params(0.8, 0.0, 1.0, 0.1, 1.2), data)
    assert value == pytest.approx(n * math.log(0.8) - 0.8 * 90, rel=1e-13)
    assert gradient[0] == pytest.approx(n / 0.8 - 90, rel=1e-12)


def test_one_event_and_no_event() -> None:
    q = Params(0.1, 0.05, 2.0, 0.05, 2.0)
    none = Data(np.zeros(0), np.zeros(0), 0.0, 10.0)
    assert log_likelihood(q, none)[0] == pytest.approx(-1.0)
    one = Data(np.array([4.0]), np.array([1.5]), 0.0, 10.0)
    triggered = 0.05 * math.exp(3.0) * (1 / 0.05 - 1 / 6.05)  # p = 2 by hand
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
    for q in (TYPICAL, LONG_MEMORY):
        path, total = compensator(q, data)
        for value, t in zip(path, data.time[data.first :], strict=True):
            assert value == pytest.approx(slow_integral(q, data, data.start, t), rel=1e-7)
        assert total == pytest.approx(slow_integral(q, data, data.start, data.end), rel=1e-7)


def test_compensator_agrees_with_the_likelihood() -> None:
    """log-likelihood = sum of log rates - expected count, from two separate computations."""
    data = random_data(9)
    logs = float(np.log(rates_at_events(TYPICAL, data)).sum())
    value = log_likelihood(TYPICAL, data)[0]
    assert compensator(TYPICAL, data)[1] == pytest.approx(logs - value, rel=1e-8)


def test_compensator_without_history_or_events() -> None:
    none = Data(np.zeros(0), np.zeros(0), 2.0, 10.0)
    assert compensator(TYPICAL, none)[1] == pytest.approx(0.5 * 8)
    late = Data(np.array([5.0]), np.array([1.0]), 2.0, 10.0)  # history does not reach the start
    path, total = compensator(TYPICAL, late)
    assert path[0] == pytest.approx(0.5 * 3)
    assert total == pytest.approx(slow_integral(TYPICAL, late, 2.0, 10.0), rel=1e-8)


def test_bad_data_are_refused() -> None:
    with pytest.raises(ValueError, match="ascend"):
        Data(np.array([2.0, 1.0]), np.zeros(2), 0, 3)
    with pytest.raises(ValueError, match="window"):
        Data(np.array([1.0, 4.0]), np.zeros(2), 0, 3)
    with pytest.raises(ValueError, match="threshold"):
        Data(np.array([1.0]), np.array([-0.1]), 0, 3)


@pytest.mark.parametrize("p", [0.98, 0.9993, 1.0, 1.0007, 1.02])
def test_slope_of_the_integral_in_p_on_both_sides_of_the_series(p: float) -> None:
    """Fixed values inside and outside the range of the series; random ones can miss it."""
    for t in (0.5, 100.0, 1e4):
        slow = quad(
            lambda y: -y * math.exp((1 - p) * y), math.log(0.02), math.log(t + 0.02), epsrel=1e-12
        )[0]
        assert float(_integral_by_p(np.array(t), 0.02, p)) == pytest.approx(slow, rel=1e-8)
