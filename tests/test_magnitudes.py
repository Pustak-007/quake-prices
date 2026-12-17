import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from quakeprices.catalog import tenths
from quakeprices.magnitudes import (
    LN10,
    Plain,
    Tapered,
    aki_density_b,
    at_least,
    corner_interval,
    fit_empirical,
    fit_plain,
    fit_tapered,
    histogram,
    log_likelihood,
    sample,
)


def test_tenths_round_halves_up_whatever_the_binary_form() -> None:
    mags = np.array([5.15, 5.85, 5.25, 5.949, 5.95, 6.0, 5.04999])
    assert tenths(mags).tolist() == [52, 59, 53, 59, 60, 60, 50]
    hundredths = np.arange(1100)
    written = np.array([float(f"{h // 100}.{h % 100:02d}") for h in hundredths])
    assert tenths(written).tolist() == ((hundredths + 5) // 10).tolist()


def test_plain_fit_is_the_maximum_and_the_error_is_its_curvature() -> None:
    counts = np.array([700, 300, 90, 40, 12, 3, 0, 1])
    fit = fit_plain(counts, 5.0)
    best = minimize_scalar(
        lambda b: -log_likelihood(Plain(b, 5.0), counts),
        bounds=(0.5, 8),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert fit.law.b == pytest.approx(best.x, rel=1e-6)
    h = 1e-3
    curve = [log_likelihood(Plain(fit.law.b + d, 5.0), counts) for d in (-h, 0, h)]
    assert fit.b_error == pytest.approx(
        (-(curve[0] - 2 * curve[1] + curve[2]) / h**2) ** -0.5, rel=1e-4
    )


def test_survival_by_hand() -> None:
    assert at_least(Plain(1.0, 5.0), np.array([5.0, 6.0, 7.0])) == pytest.approx([1, 0.1, 0.01])
    law = Tapered(1.0, 8.0, 5.0)
    by_hand = 0.001 * np.exp(10 ** (1.5 * (4.95 - 8)) - 10 ** (1.5 * (7.95 - 8)))
    assert at_least(law, np.array([8.0]))[0] == pytest.approx(by_hand, rel=1e-12)
    far = Tapered(1.0, 30.0, 5.0)  # no corner left: the plain law
    assert at_least(far, np.array([9.0]))[0] == pytest.approx(1e-4, rel=1e-9)


@pytest.mark.parametrize("law", [Plain(1.05, 5.0), Tapered(0.95, 7.0, 5.0)])
def test_sample_follows_the_law(law: Plain | Tapered) -> None:
    drawn = sample(law, 400_000, np.random.default_rng(1))
    assert drawn.min() == 50
    for strike in (5.1, 5.5, 6.0, 6.8, 7.2):
        p = float(at_least(law, np.array([strike]))[0])
        seen = np.mean(drawn >= round(strike * 10))
        assert abs(seen - p) < 4.5 * np.sqrt(p * (1 - p) / len(drawn)), strike


def test_plain_fit_recovers_b_and_ignoring_the_bins_does_not() -> None:
    rng = np.random.default_rng(2)
    drawn = sample(Plain(1.0, 5.0), 200_000, rng)
    fit = fit_plain(histogram(drawn, 5.0), 5.0)
    assert abs(fit.law.b - 1) < 4 * fit.b_error
    # Rounded values start at 5.0, true ones at 4.95: the naive formula is off by far more.
    naive = aki_density_b(drawn / 10, 5.0)
    assert naive - 1 > 20 * fit.b_error
    assert naive == pytest.approx(1 / (LN10 * (np.mean(drawn) / 10 - 5.0)))


def test_interval_of_b_covers() -> None:
    rng = np.random.default_rng(3)
    inside = 0
    for _ in range(400):
        fit = fit_plain(histogram(sample(Plain(1.0, 5.0), 800, rng), 5.0), 5.0)
        inside += abs(fit.law.b - 1) < 1.96 * fit.b_error
    assert 0.92 <= inside / 400 <= 0.98


def test_tapered_fit_recovers_the_corner_and_knows_when_there_is_none() -> None:
    rng = np.random.default_rng(4)
    bent = histogram(sample(Tapered(1.0, 7.0, 5.0), 60_000, rng), 5.0)
    fit = fit_tapered(bent, 5.0)
    low, high = corner_interval(bent, 5.0)
    assert low < 7.0 < high and high - low < 0.5
    assert fit.p_value < 1e-6
    straight = histogram(sample(Plain(1.0, 5.0), 5_000, rng), 5.0)
    assert fit_tapered(straight, 5.0).p_value > 0.01
    assert corner_interval(straight, 5.0)[1] == np.inf


def test_empirical_law_repeats_the_counts_and_extends_them() -> None:
    counts = histogram(sample(Plain(1.0, 5.0), 50_000, np.random.default_rng(5)), 5.0)
    law = fit_empirical(counts, 5.0, 6.5)
    for strike in (5.0, 5.3, 6.0, 6.5):
        seen = counts[round((strike - 5) * 10) :].sum() / counts.sum()
        assert at_least(law, np.array([strike]))[0] == pytest.approx(seen, rel=1e-12)
    ratio = at_least(law, np.array([7.5]))[0] / at_least(law, np.array([6.5]))[0]
    assert ratio == pytest.approx(10**-law.tail_b, rel=1e-12)
    drawn = sample(law, 400_000, np.random.default_rng(6))
    assert np.mean(drawn >= 60) == pytest.approx(counts[10:].sum() / counts.sum(), rel=0.03)


def test_histogram_refuses_events_below_the_threshold() -> None:
    with pytest.raises(ValueError, match="below"):
        histogram(np.array([49, 50]), 5.0)
