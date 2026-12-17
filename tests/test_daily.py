"""No forecast may depend on anything that happens at or after its moment."""

import numpy as np
import pytest

from quakeprices.catalog import day
from quakeprices.daily import (
    LAW_START,
    STRIKES,
    Model,
    count_chances,
    etas,
    fit_before,
    poisson,
    recent_rate,
    shares,
)
from quakeprices.etas import Params
from quakeprices.magnitudes import Tapered
from quakeprices.simulate import simulate

CUT = day("2008-01-01")


@pytest.fixture(scope="module")
def catalogue() -> tuple[np.ndarray, np.ndarray]:
    truth = Params(mu=1.0, k=0.02, alpha=1.5, c=0.02, p=1.2)
    rng = np.random.default_rng(5)
    return simulate(truth, Tapered(1.0, 8.5, 5.0), day("1998-01-01"), day("2009-01-01"), rng)


def changed_after(time: np.ndarray, tenth: np.ndarray, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """The same past, and a future of constant M9.5, the first one exactly at the cut."""
    keep = time < cut
    later = np.linspace(cut, cut + 300, 900)
    return np.append(time[keep], later), np.append(tenth[keep], np.full(900, 95))


def test_fit_does_not_see_the_future(catalogue: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = fit_before(*catalogue, CUT), fit_before(*changed_after(*catalogue, CUT), CUT)
    assert (a.params, a.law, a.rate) == (b.params, b.law, b.rate)
    past = catalogue[0][catalogue[0] < CUT]
    assert a.rate == pytest.approx((past >= day("2000-01-01")).sum() / (CUT - day("2000-01-01")))


def test_forecasts_do_not_see_the_future(catalogue: tuple[np.ndarray, np.ndarray]) -> None:
    model = fit_before(*catalogue, CUT)
    for moment in (CUT, CUT + 17, CUT + 17.25):
        one = np.array([moment])
        other = changed_after(*catalogue, moment)
        assert np.array_equal(etas(model, *catalogue, one), etas(model, *other, one))
        assert np.array_equal(recent_rate(catalogue[0], one), recent_rate(other[0], one))


def test_forecast_sees_the_past(catalogue: tuple[np.ndarray, np.ndarray]) -> None:
    """An M8 a minute before the moment raises every chance; a minute later it changes nothing."""
    model = fit_before(*catalogue, CUT)
    moment = np.array([CUT + 10])
    plain = etas(model, *catalogue, moment)
    for minute, louder in ((-1, True), (1, False)):
        at = CUT + 10 + minute / 1440
        place = int(np.searchsorted(catalogue[0], at))
        time, tenth = np.insert(catalogue[0], place, at), np.insert(catalogue[1], place, 80)
        assert np.all(etas(model, time, tenth, moment) < plain) == louder


def test_recent_rate_by_hand() -> None:
    time = np.array([0.0, 1.0, 5.0, 9.0, 10.0])
    assert recent_rate(time, np.array([10.0]), 9.0) == pytest.approx([3 / 9])


def test_poisson_and_shares_by_hand(catalogue: tuple[np.ndarray, np.ndarray]) -> None:
    model = fit_before(*catalogue, CUT)
    tail = model.law.survival(STRIKES / 10 - 0.05)
    assert poisson(model, np.array([2.0]), 0.5)[0] == pytest.approx(np.exp(-tail))
    used = catalogue[1][(catalogue[0] >= LAW_START) & (catalogue[0] < CUT)]
    assert tail[0] == pytest.approx((used >= 52).mean())
    assert shares(np.array([0, 52, 60, 71])).tolist() == [0.25] + [0.5] * 4 + [0.75] * 5


def test_yearly_count_is_the_convolution_of_its_days(
    catalogue: tuple[np.ndarray, np.ndarray],
) -> None:
    """Counts above the size wrap around, in the sum as in the days, so this holds exactly."""
    model: Model = fit_before(*catalogue, CUT)
    moments = CUT + np.arange(12)
    whole = count_chances(model, *catalogue, moments, 512)
    product = np.ones(257, complex)
    for i in range(12):
        product *= np.fft.rfft(count_chances(model, *catalogue, moments[i : i + 1], 512))
    assert whole == pytest.approx(np.fft.irfft(product, 512), abs=1e-13)
    assert whole.min() > -1e-13 and whole.sum() == pytest.approx(1)
