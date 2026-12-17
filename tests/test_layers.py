"""The layer against a process without memory, properties of the transform, and algebra."""

import numpy as np
import pytest
from cat_bond import mean_counts, tail_check
from scipy.stats import norm

from quakeprices.etas import Params, decay_rates
from quakeprices.forecast import poisson_none, states
from quakeprices.layers import YEAR, Load, expected_loss, loaded, par_spread, reached
from quakeprices.magnitudes import Plain
from quakeprices.simulate import simulate

LAW = Plain(1.0, 5.0)
LEVELS = np.arange(86, 91)


def test_without_aftershocks_the_chance_is_poisson() -> None:
    q = Params(mu=4.0, k=1e-12, alpha=1.0, c=0.02, p=1.1)
    found = reached(q, LAW, np.zeros(len(decay_rates())), LEVELS, 3)
    exact = [1 - poisson_none(LAW, np.array(4.0 * YEAR * n), LEVELS) for n in (1, 2, 3)]
    assert found == pytest.approx(np.array(exact), rel=1e-6)


def test_years_with_aftershocks_agree_with_simulation() -> None:
    q = Params(mu=0.05, k=0.01, alpha=1.5, c=0.02, p=1.1)
    levels = np.array([62, 66, 70])
    history = (np.array([-20.0, -1.0]), np.array([80, 75]))
    state = states(q, history[0], history[1] / 10 - 5.0, np.array([0.0]))[0]
    found = reached(q, LAW, state, levels, 2)
    rng = np.random.default_rng(3)
    hits = np.zeros((2, 3))
    n = 4000
    for _ in range(n):
        time, mag = simulate(q, LAW, 0.0, 2 * YEAR, rng, history)
        for y in (0, 1):
            hits[y] += mag[time < YEAR * (y + 1)].max(initial=0) >= levels
    assert np.all(np.abs(hits / n - found) < 4 * np.sqrt(found * (1 - found) / n))


def test_normal_load_shifts_a_normal_loss_by_its_price() -> None:
    """Wang 2000: a normal loss stays normal, with its mean moved by price times deviation."""
    x = np.linspace(-3, 3, 13)
    assert Load(0.6).apply(norm.sf(x)) == pytest.approx(norm.sf(x - 0.6), abs=1e-14)


def test_load_of_zero_changes_nothing_and_many_degrees_of_freedom_are_normal() -> None:
    p = np.array([[0.01, 0.002], [0.03, 0.005]])
    assert loaded(p, Load(0.0)) == pytest.approx(p, abs=1e-14)
    assert loaded(p, Load(0.5, 10**7)) == pytest.approx(loaded(p, Load(0.5)), rel=1e-5)


def test_student_load_against_the_definition_worked_by_hand() -> None:
    """With one degree of freedom the law is Cauchy, which has a closed form."""
    p = np.array([0.01, 0.2])
    expected = 0.5 + np.arctan(norm.ppf(p) + 0.471) / np.pi
    assert Load(0.471, 1).apply(p) == pytest.approx(expected, abs=1e-14)


def test_load_acts_on_the_chance_of_each_year() -> None:
    each = np.array([0.02, 0.01])  # the same every year, so years can be multiplied
    chance = np.array([1 - (1 - each) ** n for n in (1, 2, 3)])
    up = Load(0.471, 7).apply(each)
    found = loaded(chance, Load(0.471, 7))
    assert found == pytest.approx(np.array([1 - (1 - up) ** n for n in (1, 2, 3)]), rel=1e-12)


def test_par_spread_balances_the_two_legs() -> None:
    chance = np.array([[0.04, 0.02], [0.08, 0.04], [0.12, 0.06]])
    lost = expected_loss(chance)
    assert lost == pytest.approx([0.03, 0.06, 0.09])
    assert par_spread(chance) * (1 + 0.97 + 0.94) == pytest.approx(0.09)
    digital = np.array([[0.02], [1 - 0.98**2], [1 - 0.98**3]])
    assert par_spread(digital) == pytest.approx(0.02)  # a constant yearly chance is the spread


def test_mean_count_of_a_process_without_aftershocks_and_of_a_simulated_one() -> None:
    still = Params(mu=4.0, k=1e-12, alpha=1.0, c=0.02, p=1.1)
    nothing = np.zeros(len(decay_rates()))
    years = np.array([1, 2, 3])
    assert mean_counts(still, LAW, nothing) == pytest.approx(4.0 * YEAR * years, rel=1e-3)
    q = Params(mu=0.05, k=0.02, alpha=1.5, c=0.02, p=1.2)
    rng = np.random.default_rng(4)
    counts = [len(simulate(q, LAW, 0.0, 3 * YEAR, rng)[0]) for _ in range(4000)]
    error = np.std(counts) / np.sqrt(len(counts))
    assert abs(np.mean(counts) - mean_counts(q, LAW, nothing)[2]) < 4 * error


def test_tail_check_scales_from_the_join_and_gives_the_exact_interval() -> None:
    tenth = np.repeat([64, 65, 71, 86], [50, 899, 100, 1])
    rows = {r["level"]: r for r in tail_check(tenth, {"plain": LAW})}
    assert rows[7.0]["expected"]["plain"] == pytest.approx(1000 * 10**-0.5)
    assert [rows[x]["seen"] for x in (7.0, 8.5, 9.0)] == [101, 1, 0]
    # Published limits for a count of one and of none (Garwood 1936).
    assert (rows[8.5]["low"], rows[8.5]["high"]) == pytest.approx((0.0253, 5.5716), abs=1e-4)
    assert rows[9.0]["high"] == pytest.approx(3.6889, abs=1e-4)
