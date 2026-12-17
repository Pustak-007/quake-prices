import numpy as np
import pytest
from scipy.stats import norm

from quakeprices import completeness as c
from quakeprices.catalog import Catalog
from quakeprices.magnitudes import Plain, histogram, sample


def catalog(time: list[float], mag: list[float], lat: list[float]) -> Catalog:
    n = len(time)
    return Catalog(
        time=np.array(time), mag=np.array(mag), lat=np.array(lat), lon=np.zeros(n),
        updated=np.array(time), mag_type=np.full(n, "mw"), reviewed=np.full(n, True),
        id=np.arange(n).astype(str),
    )  # fmt: skip


def test_sharp_cutoff_is_found_by_all_methods() -> None:
    drawn = sample(Plain(1.0, 4.5), 60_000, np.random.default_rng(1))
    drawn = drawn[(drawn >= 50) | (np.random.default_rng(2).random(len(drawn)) < 0.2)]
    found = c.all_methods(histogram(drawn, 4.5), 4.5)
    assert found["max_curvature"] == 5.0
    assert found["goodness_of_fit"] == pytest.approx(5.0, abs=0.11)
    assert found["b_stability"] == pytest.approx(5.0, abs=0.11)


def test_slow_fade_fools_max_curvature_but_not_b_stability() -> None:
    rng = np.random.default_rng(3)
    drawn = sample(Plain(1.0, 4.0), 400_000, rng)
    seen = drawn[rng.random(len(drawn)) < norm.cdf(drawn / 10, 4.7, 0.25)]
    counts = histogram(seen[seen >= 45], 4.5)
    peak, stable = c.max_curvature(counts, 4.5), c.b_stability(counts, 4.5)
    assert peak is not None and stable is not None
    assert norm.cdf(peak, 4.7, 0.25) < 0.9  # misses more than a tenth of the events
    assert norm.cdf(stable, 4.7, 0.25) > 0.9


def test_complete_catalogue_and_too_few_events() -> None:
    drawn = sample(Plain(1.1, 4.5), 50_000, np.random.default_rng(5))
    assert set(c.all_methods(histogram(drawn, 4.5), 4.5).values()) == {4.5}
    assert set(c.all_methods(np.array([20, 5, 1, 0, 0, 0]), 4.5).values()) == {None}


def test_stack_uses_place_time_and_skips_shocks_inside_a_larger_sequence() -> None:
    quakes = catalog(
        time=[0.0, 0.5, 0.6, 2.0, 5.0, 5.5],
        mag=[8.0, 5.0, 5.1, 5.2, 7.9, 5.3],
        lat=[0.0, 0.1, 60.0, 0.1, 0.2, 0.1],  # the third is far away
    )
    stacks, used = c.after_large_shocks(quakes, 7.5, 9.0, np.array([0.0, 1.0, 10.0]))
    assert used == 1  # the 7.9 follows the 8.0
    assert stacks[0].tolist() == [50]
    assert stacks[1].tolist() == [52, 79, 53]
    assert c.small_share(np.array([49, 50, 52, 79]), 5.0, 5.2) == (pytest.approx(1 / 3), 3)
