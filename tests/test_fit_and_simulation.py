import math

import numpy as np
import pytest
from scipy.stats import kstest

from quakeprices.etas import Data, Params, compensator, kernel_integral, kernel_wait, log_likelihood
from quakeprices.fit import fit, from_free, to_free
from quakeprices.magnitudes import Plain, Tapered
from quakeprices.residuals import residuals
from quakeprices.simulate import branching_ratio, simulate

LAW = Tapered(1.0, 8.0, 5.0)
TRUE = Params(mu=1.0, k=0.02, alpha=1.5, c=0.02, p=1.3)


def as_data(time: np.ndarray, mag: np.ndarray, start: float, end: float) -> Data:
    return Data(time, mag / 10 - 5.0, start, end)


def test_branching_ratio_by_hand() -> None:
    # Bins of a plain law are geometric with q = 10**-0.1; the sum is a geometric series.
    q, g = 10**-0.1, math.exp(0.15)
    by_hand = (1 - q) / (1 - q * g) * 0.02 * 0.02**-0.3 / 0.3
    assert branching_ratio(TRUE, Plain(1.0, 5.0), largest=60.0) == pytest.approx(by_hand, rel=1e-6)
    long = Params(1.0, 0.02, 1.5, 0.02, 1.0)  # p = 1: grows with the logarithm of the horizon
    by_hand = (1 - q) / (1 - q * g) * 0.02 * math.log(1 + 100 / 0.02)
    assert branching_ratio(long, Plain(1.0, 5.0), 100, 60.0) == pytest.approx(by_hand, rel=1e-6)
    assert branching_ratio(long, Plain(1.0, 5.0)) == np.inf


def test_no_triggering_gives_a_poisson_process() -> None:
    quiet = Params(2.0, 0.0, 1.5, 0.02, 1.3)
    rng = np.random.default_rng(1)
    counts = [len(simulate(quiet, LAW, 0, 50, rng)[0]) for _ in range(2000)]
    assert np.mean(counts) == pytest.approx(100, abs=4 * 10 / math.sqrt(2000))
    assert np.var(counts) == pytest.approx(100, rel=0.15)


def test_number_of_direct_and_later_aftershocks_of_one_shock() -> None:
    """One M8 and nearly no background: the mean count solves a one-line recursion."""
    q = Params(1e-12, 1e-5, 2.0, 0.01, 3.0)  # p = 3: nearly all aftershocks come within the window
    rng = np.random.default_rng(2)
    past = (np.array([0.0]), np.array([80]))
    counts = np.array([len(simulate(q, LAW, 0.0, 1e4, rng, past)[0]) for _ in range(4000)])
    n = branching_ratio(q, LAW)
    expected = 1e-5 / (2 * 0.01**2) * math.exp(6.0) / (1 - n)
    assert counts.mean() == pytest.approx(expected, abs=4 * counts.std() / math.sqrt(4000))


@pytest.mark.parametrize("p", [0.9, 1.0, 1.5])
def test_history_gives_the_expected_count_in_a_later_window(p: float) -> None:
    q = Params(1e-12, 0.02, 2.0, 0.5, p)
    rng = np.random.default_rng(3)
    past = (np.array([0.0]), np.array([80]))
    first = []  # with a short window, later generations hardly matter: compare from below and above
    for _ in range(4000):
        t, _m = simulate(q, LAW, 3.0, 3.2, rng, past)
        assert np.all((t >= 3.0) & (t < 3.2))
        first.append(len(t))
    share = float(np.diff(kernel_integral(np.array([3.0, 3.2]), 0.5, p))[0])
    direct = 0.02 * math.exp(6.0) * share
    error = 4 * np.std(first) / math.sqrt(4000)
    assert direct - error < np.mean(first) < direct / (1 - branching_ratio(q, LAW, 0.2)) + error


def test_aftershocks_of_history_follow_the_kernel_inside_the_window() -> None:
    q = Params(1e-12, 1e-3, 2.0, 0.5, 1.2)
    past = (np.array([0.0]), np.array([90]))
    rng = np.random.default_rng(8)
    t = np.concatenate([simulate(q, LAW, 3.0, 6.0, rng, past)[0] for _ in range(300)])
    share = kernel_integral(np.append(t, [3.0, 6.0]), 0.5, 1.2)
    uniform = (share[:-2] - share[-2]) / (share[-1] - share[-2])
    direct = 300 * 1e-3 * math.exp(8) * (share[-1] - share[-2])
    assert abs(len(t) - direct) < 4 * math.sqrt(direct)
    assert kstest(uniform, "uniform").pvalue > 0.001  # later generations are rare with this k


def test_count_that_is_right_only_at_the_end_is_noticed() -> None:
    """Twice the expected events in the first half of the window and none in the second."""
    rng = np.random.default_rng(9)
    r = residuals(np.sort(rng.uniform(0, 500, 1000)), 1000.0)
    assert r.path_p < 1e-100
    assert r.path_distance == pytest.approx(0.5 * math.sqrt(1000), rel=0.05)


def test_simulated_catalogues_pass_the_residual_test_and_a_wrong_rate_fails() -> None:
    rng = np.random.default_rng(4)
    t, m = simulate(TRUE, LAW, 0, 4000, rng)
    data = as_data(t, m, 1000, 4000)
    n = len(t) - data.first

    def check(q: Params) -> tuple[float, float, float]:
        r = residuals(*compensator(q, data))
        assert r.n == n
        return r.ks_p, r.lag_p, r.path_p

    assert min(check(TRUE)) > 0.001
    poisson = Params(n / 3000, 0.0, 1.5, 0.02, 1.3)
    assert check(poisson)[0] < 1e-6  # no clustering in the model: steps far from exponential


def test_steps_of_many_catalogues_are_exponential() -> None:
    rng = np.random.default_rng(5)
    steps = []
    for _ in range(40):
        t, m = simulate(TRUE, LAW, 0, 400, rng)
        steps.append(np.diff(compensator(TRUE, as_data(t, m, 0, 400))[0]))
    assert kstest(np.concatenate(steps), "expon").pvalue > 0.001


def test_fit_stands_on_a_maximum_near_the_truth() -> None:
    rng = np.random.default_rng(6)
    t, m = simulate(TRUE, LAW, 0, 12_000, rng)
    data = as_data(t, m, 2000, 12_000)
    found = fit(data)
    assert np.abs(found.gradient).max() < 0.05
    assert found.at_bound == ()
    assert found.log_likelihood >= log_likelihood(TRUE, data)[0]
    z = (to_free(found.params) - to_free(TRUE)) / np.sqrt(np.diag(found.covariance))
    assert np.abs(z).max() < 4
    low, high = found.interval()
    half = 1.959964 * np.sqrt(np.diag(found.covariance))
    assert to_free(high) - to_free(found.params) == pytest.approx(half, rel=1e-6)
    assert to_free(found.params) - to_free(low) == pytest.approx(half, rel=1e-6)
    other = fit(data, Params(0.1, 0.5, 0.5, 1.0, 2.5))  # from far away: the same place
    assert to_free(other.params) == pytest.approx(to_free(found.params), abs=2e-3)


def test_free_coordinates_round_trip() -> None:
    assert from_free(to_free(TRUE)).array() == pytest.approx(TRUE.array(), rel=1e-14)


def test_explosive_parameters_are_stopped() -> None:
    with pytest.raises(RuntimeError, match="branching"):
        simulate(Params(1, 0.5, 1.5, 0.02, 1.3), LAW, 0, 1e5, np.random.default_rng(0), limit=10**5)


def test_parameter_on_the_edge_has_no_error_and_the_others_keep_theirs() -> None:
    """Two shocks with aftershocks exactly where the law expects them, and no background."""
    total = float(kernel_integral(np.array(100.0), 0.05, 1.1))
    first, second = (kernel_wait((np.arange(n) + 0.5) / n * total, 0.05, 1.1) for n in (400, 150))
    t = np.concatenate([[0.0], first, [100.0], 100 + second])
    m = np.concatenate([[85], np.full(400, 50), [80], np.full(150, 50)])
    found = fit(as_data(t, m, 1e-9, 200))
    assert found.at_bound == (0,)
    assert np.isnan(found.errors()[0])
    assert np.all(np.isfinite(found.errors()[1:]))


def test_correlation_is_between_neighbours() -> None:
    """Steps that repeat every second value: neighbours are independent, the next but one equal."""
    rng = np.random.default_rng(6)
    steps = np.repeat(rng.exponential(size=(1000, 2)), 2, axis=0).ravel()
    path = np.cumsum(steps)
    found = residuals(path, float(path[-1])).lag_correlation
    assert abs(found) < 0.1
    pairs = np.cumsum(np.repeat(rng.exponential(size=2000), 2))  # here neighbours are equal
    assert 0.4 < residuals(pairs, float(pairs[-1])).lag_correlation < 0.6
