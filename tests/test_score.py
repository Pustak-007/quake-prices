import math

import numpy as np
import pytest

from quakeprices.score import (
    bootstrap_means,
    classes,
    daily_largest,
    log_score,
    mean_interval,
    outcome,
    reliability,
)

STRIKES = np.array([52, 54, 56])


def test_classes_and_outcomes_by_hand() -> None:
    chances = classes(np.array([[0.1, 0.5, 0.8]]))
    assert chances[0] == pytest.approx([0.1, 0.4, 0.3, 0.2])
    # 5.2 pays the 5.2 strike; a day without events is below all of them.
    assert outcome(np.array([0, 51, 52, 53, 54, 56, 90]), STRIKES).tolist() == [0, 0, 1, 1, 2, 3, 3]
    with pytest.raises(ValueError, match="higher strike"):
        classes(np.array([[0.5, 0.4]]))


def test_log_score_picks_the_class_that_happened() -> None:
    chances = np.array([[0.1, 0.9], [1.0, 0.0]])
    assert log_score(chances, np.array([1, 0])) == pytest.approx([math.log(0.9), 0])
    assert log_score(chances, np.array([0, 1]))[1] == -np.inf


def test_interval_of_independent_values_is_the_normal_one() -> None:
    """With blocks of one value the bootstrap is the ordinary one, whose limits are known."""
    values = np.random.default_rng(2).normal(3.0, 2.0, 4000)
    found = mean_interval(values, block=1.0, draws=20_000)
    error = values.std() / np.sqrt(len(values))
    assert found.value == values.mean()
    assert found.low == pytest.approx(values.mean() - 1.95996 * error, abs=0.05 * error)
    assert found.high == pytest.approx(values.mean() + 1.95996 * error, abs=0.05 * error)
    half = mean_interval(values, block=1.0, draws=20_000, level=0.5)
    assert half.high - half.low == pytest.approx(2 * 0.67449 * error, abs=0.05 * error)


def test_truth_scores_best_on_average() -> None:
    truth, other = np.array([0.2, 0.5, 0.3]), np.array([0.3, 0.4, 0.3])
    assert truth @ np.log(truth) > truth @ np.log(other)


def test_daily_largest_uses_utc_midnights() -> None:
    time = np.array([9.999999, 10.0, 10.5, 12.999999, 13.0])
    got = daily_largest(time, np.array([90, 51, 63, 70, 99]), 10.0, 3)
    assert got.tolist() == [63, 0, 70]


def test_bootstrap_with_block_one_is_the_usual_one() -> None:
    values = np.random.default_rng(0).normal(size=400)
    spread = bootstrap_means(values, 1.0, 4000, np.random.default_rng(1)).std()
    assert spread == pytest.approx(values.std() / 20, rel=0.05)


def test_bootstrap_keeps_neighbours_together() -> None:
    """For a period-2 series, blocks of even length have mean zero; single days do not."""
    values = np.tile([1.0, -1.0], 200)
    rng = np.random.default_rng(2)
    long, single = (bootstrap_means(values, b, 1000, rng).std() for b in (40.0, 1.0))
    assert long < single / 3


def test_bootstrap_matches_the_formula_of_politis_and_romano() -> None:
    """Their exact variance of the resampled mean, from the circular autocovariances."""
    rng = np.random.default_rng(3)
    x = np.zeros(300)
    for i in range(1, 300):
        x[i] = 0.7 * x[i - 1] + rng.normal()
    n, q, z = 300, 1 / 10, x - x.mean()
    covariance = np.array([z @ np.roll(z, -k) / n for k in range(n)])
    k = np.arange(1, n)
    exact = (covariance[0] + 2 * ((1 - k / n) * (1 - q) ** k) @ covariance[1:]) / n
    drawn = bootstrap_means(x, 10.0, 20_000, rng).var()
    assert drawn == pytest.approx(exact, rel=0.05)


def test_interval_is_repeatable_and_columns_stay_together() -> None:
    x = np.random.default_rng(4).normal(size=100)
    assert mean_interval(x, 5, 200) == mean_interval(x, 5, 200)
    pair = bootstrap_means(np.column_stack([x, 2 * x]), 5, 50, np.random.default_rng(5))
    assert pair[:, 1] == pytest.approx(2 * pair[:, 0])


def test_reliability_by_hand() -> None:
    rows = reliability(np.array([0.0, 0.01, 0.25, 0.25, 1.0]), np.array([0, 0, 1, 0, 1]))
    assert [(r["from"], r["days"], r["seen"]) for r in rows] == [
        (0, 2, 0),
        (0.2, 2, 0.5),
        (0.9, 1, 1),
    ]
