"""Rules of Part B on invented quotes, candles and catalogues, written before any price was seen."""

import itertools
import math

import numpy as np
import pytest

from quakeprices.catalog import day
from quakeprices.daily import LOW, STRIKES, etas, fit_before
from quakeprices.etas import Params
from quakeprices.forecast import below, solve, states
from quakeprices.intraday import DELAY, Forecaster, ratio_interval
from quakeprices.magnitudes import Tapered
from quakeprices.market import (
    UNIT,
    Hours,
    Market,
    Quote,
    Trade,
    decide,
    event_day,
    fee_cents,
    hours,
    log_score,
    quote_at,
    settled_yes,
    strike_of,
    units,
)
from quakeprices.score import mean_interval
from quakeprices.simulate import simulate

# The exchange's general trading fee table (schedule "last updated and effective: July 7, 2026"):
# price in cents, fee in cents for 1 contract and for 100 contracts. All 21 rows.
TABLE = {
    1: (1, 7), 5: (1, 34), 10: (1, 63), 15: (1, 90), 20: (2, 112), 25: (2, 132), 30: (2, 147),
    35: (2, 160), 40: (2, 168), 45: (2, 174), 50: (2, 175), 55: (2, 174), 60: (2, 168),
    65: (2, 160), 70: (2, 147), 75: (2, 132), 80: (2, 112), 85: (1, 90), 90: (1, 63),
    95: (1, 34), 99: (1, 7),
}  # fmt: skip


def test_fee_gives_every_row_of_the_table() -> None:
    for cents, (one, hundred) in TABLE.items():
        assert fee_cents(cents * 100) == one
        assert fee_cents(cents * 100, 100) == hundred


def test_other_rates_do_not_give_the_table() -> None:
    """The table pins the rate: 0.069 and 0.071 miss rows (in thousandths, rounded up)."""
    for rate in (69, 71):
        wrong = sum(
            -(-rate * n * c * (100 - c) // 100_000) != fee
            for c, row in TABLE.items()
            for n, fee in zip((1, 100), row, strict=True)
        )
        assert wrong > 0


def test_fee_rounds_up_exactly() -> None:
    assert fee_cents(0) == fee_cents(UNIT) == 0
    assert fee_cents(5000, 4) == 7  # 0.07 * 4 * 0.25 = $0.07 exactly: no rounding up
    assert fee_cents(5000, 3) == 6  # $0.0525 -> 6 cents
    assert fee_cents(1234) == math.ceil(0.07 * 0.1234 * 0.8766 * 100)
    with pytest.raises(ValueError):
        fee_cents(UNIT + 1)


def test_prices_are_read_exactly() -> None:
    assert units("0.0500") == 500
    assert units("1.0000") == UNIT
    assert units("0.07") == 700
    assert units(None) == -1
    with pytest.raises(ValueError):
        units("0.12345")


def test_log_score_by_hand() -> None:
    got = log_score(np.array([0.8, 0.8, 0.0]), np.array([True, False, False]))
    assert got == pytest.approx([math.log(0.8), math.log(0.2), 0.0])
    assert log_score(np.array([0.0]), np.array([True]))[0] == -np.inf


def candle(end: int, bid: str, ask: str, new: bool = True) -> dict[str, object]:
    key = "close_dollars" if new else "close"
    return {"end_period_ts": end, "yes_bid": {key: bid}, "yes_ask": {key: ask}}


def market(opened: int = 0, closed: int = 10**6) -> Market:
    return Market("T", "E", 0.0, 52, opened, closed, closed, "yes", "1.0000", 0.0)


def test_candles_both_schemas_repeats_and_conflicts() -> None:
    h = hours([candle(7200, "0.4000", "0.4500"), candle(3600, "0.30", "0.35", new=False),
               candle(7200, "0.4000", "0.4500"), candle(10800, "0.4050", "0.4500")])  # fmt: skip
    assert h.end.tolist() == [3600, 7200, 10800]
    assert h.bid.tolist() == [3000, 4000, 4050]
    assert (h.repeated, h.off_cent) == (1, 1)
    with pytest.raises(ValueError, match="different candles"):
        hours([candle(3600, "0.30", "0.35"), candle(3600, "0.31", "0.35")])


def test_quote_at_a_moment() -> None:
    h = hours([candle(3600, "0.30", "0.35"), candle(7200, "0.40", "0.45"),
               candle(14400, "0.50", "0.55")])  # fmt: skip
    m = market(opened=100, closed=20000)
    assert quote_at(h, m, 7200) == Quote(4000, 4500)  # the candle that ends at the moment
    assert quote_at(h, m, 7199) == Quote(3000, 3500)
    assert quote_at(h, m, 10800) == Quote(4000, 4500)  # an hour without a candle: no change
    assert quote_at(h, m, 3599) == "no candle"
    assert quote_at(h, m, 100) == "not open"
    assert quote_at(h, m, 20000) == "closed"
    assert Quote(4000, 4500).mid == pytest.approx(0.425)


def test_strikes_quoted_on_one_side_do_not_count() -> None:
    m = market()
    cases = (
        ("0.0000", "0.05", "no bid"), ("0.0099", "0.05", "no bid"), ("0.95", "1.0000", "no ask"),
        ("0.95", "0.9901", "no ask"), ("0.40", "0.40", "bid not below ask"),
        ("0.41", "0.40", "bid not below ask"),
    )  # fmt: skip
    for bid, ask, why in cases:
        assert quote_at(hours([candle(60, bid, ask)]), m, 3600) == why
    assert quote_at(hours([candle(60, "0.01", "0.99")]), m, 3600) == Quote(100, 9900)
    assert isinstance(quote_at(Hours(*(np.array([], np.int64),) * 3, 0, 0), m, 3600), str)


def test_trade_rule_with_fee_and_margin() -> None:
    quote = Quote(4000, 5000)  # Yes ask $0.50, fee 2 cents; No costs $0.60, fee 2 cents
    trade = decide(0.6, quote, 0.02)  # 0.60 - 0.50 - 0.02 = 0.08 > 0.02
    assert trade is not None and trade.yes_side and (trade.price, trade.fee) == (5000, 2)
    assert trade.profit(True) == pytest.approx(0.48)
    assert trade.profit(False) == pytest.approx(-0.52)
    assert decide(0.6, quote, 0.1) is None
    assert decide(0.53, quote, 0.0) is not None  # 0.01 > 0
    assert decide(0.53, quote, 0.02) is None
    trade = decide(0.2, quote, 0.02)  # No: 0.80 - 0.60 - 0.02 = 0.18
    assert trade is not None and not trade.yes_side and (trade.price, trade.fee) == (6000, 2)
    assert trade.profit(False) == pytest.approx(0.38)
    assert trade.profit(True) == pytest.approx(-0.62)
    assert decide(0.45, quote, 0.02) is None  # inside the spread
    assert decide(0.9899, Quote(9700, 9800), 0.0) is None  # 0.9899 - 0.98 - 0.01 < 0
    assert decide(0.9901, Quote(9700, 9800), 0.0) is not None
    assert decide(0.9801, Quote(9900, 9950), 0.0) is None  # No costs 0.01 + fee 0.01 > 0.0199
    assert decide(0.9799, Quote(9900, 9950), 0.0) == Trade(False, 100, 1)


def test_settlement_needs_result_and_value_to_agree() -> None:
    def with_(result: str, value: str | None) -> Market:
        return Market("T", "E", 0.0, 52, 0, 1, 1, result, value, 0.0)

    assert settled_yes(with_("yes", "1.0000")) is True
    assert settled_yes(with_("no", "0.0000")) is False
    assert settled_yes(with_("yes", "0.0000")) is None
    assert settled_yes(with_("no", None)) is None
    assert settled_yes(with_("", "0.0000")) is None
    assert settled_yes(with_("void", "0.5000")) is None


def test_names_of_days_and_strikes() -> None:
    assert event_day("KXBIGGESTQUAKE-01DEC26") == day("2026-12-01")
    assert math.isnan(event_day("KXBIGGESTQUAKE-25"))
    assert strike_of({"ticker": "X-02SEP26-6.0", "floor_strike": 6}) == 60
    assert strike_of({"ticker": "X-25-8.2", "floor_strike": 8.199999}) == 82
    with pytest.raises(ValueError):
        strike_of({"ticker": "X-02SEP26-6.0", "floor_strike": 6.2})


def test_ratio_interval_ignores_days_without_a_value() -> None:
    values = np.random.default_rng(3).normal(size=200)
    every = np.ones(200, bool)
    one, two = ratio_interval(values, every, 7.0, 2000), mean_interval(values, 7.0, 2000)
    assert (one.value, one.low, one.high) == pytest.approx((two.value, two.low, two.high))
    some = np.random.default_rng(4).random(200) < 0.6
    other = np.where(some, values, 1e9)
    assert ratio_interval(other, some, 7.0, 2000) == ratio_interval(values, some, 7.0, 2000)
    assert ratio_interval(values, some, 7.0, 2000).value == pytest.approx(values[some].mean())
    flat = ratio_interval(np.full(200, 0.25), some, 7.0, 2000)
    assert flat.low == pytest.approx(0.25) and flat.high == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ratio_interval(values, np.zeros(200, bool), 7.0)


DAY0 = day("2008-06-10")


@pytest.fixture(scope="module")
def forecaster() -> tuple[Forecaster, np.ndarray, np.ndarray]:
    truth = Params(mu=1.0, k=0.02, alpha=1.5, c=0.02, p=1.2)
    time, tenth = simulate(
        truth, Tapered(1.0, 8.5, 5.0), day("1998-01-01"), DAY0, np.random.default_rng(5)
    )
    return Forecaster(fit_before(time, tenth, day("2008-01-01"))), time, tenth


def with_event(
    time: np.ndarray, tenth: np.ndarray, when: float, size: int
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(np.append(time, when), kind="stable")
    return np.append(time, when)[order], np.append(tenth, size)[order]


def test_event_inside_the_last_hour_is_not_used(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    f, time, tenth = forecaster
    for hour in (0, 6, 12, 18):
        moment = DAY0 + hour / 24
        base = f.chance(time, tenth, DAY0, moment)
        late = f.chance(*with_event(time, tenth, moment - DELAY + 1e-6, 75), DAY0, moment)
        assert np.array_equal(base[0], late[0]) and np.array_equal(base[1], late[1])
        early = f.chance(*with_event(time, tenth, moment - DELAY - 1e-4, 75), DAY0, moment)
        assert np.all(early[0] > base[0])


def test_chance_at_midnight_is_the_daily_forecast_of_the_cut_history(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    f, time, tenth = forecaster
    t, m = with_event(time, tenth, DAY0 - 0.5 / 24, 70)  # inside the hour before midnight
    seen = t < DAY0 - DELAY
    expected = 1 - etas(f.model, t[seen], m[seen], np.array([DAY0]))[0]
    chance, reached = f.chance(t, m, DAY0, DAY0)
    assert chance == pytest.approx(expected, rel=1e-12)
    assert not reached.any()
    no_cut, _ = f.chance(t, m, DAY0, DAY0, delay=0.0)
    assert np.all(no_cut > chance)


def test_known_events_of_the_day_decide_strikes(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    f, time, tenth = forecaster
    t, m = with_event(time, tenth, DAY0 + 2 / 24, 61)
    chance, reached = f.chance(t, m, DAY0, DAY0 + 6 / 24)
    assert reached.tolist() == (STRIKES <= 61).tolist()
    assert np.all(chance[reached] == 1.0) and np.all(chance[~reached] < 1)
    # The same event an hour before midnight of the day before decides nothing.
    t, m = with_event(time, tenth, DAY0 - 2 / 24, 61)
    assert not f.chance(t, m, DAY0, DAY0 + 6 / 24)[1].any()


def test_shorter_windows_give_smaller_chances_on_a_quiet_day(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    f, time, tenth = forecaster
    quiet = time < DAY0 - 1  # nothing in the last day before the day, nothing during it
    chances = [f.chance(time[quiet], tenth[quiet], DAY0, DAY0 + h / 24)[0] for h in (0, 6, 12, 18)]
    for a, b in itertools.pairwise(chances):
        assert np.all(b < a)
    assert np.all(np.diff(chances[0]) < 0)  # higher strikes are less likely
    with pytest.raises(ValueError):
        f.chance(time, tenth, DAY0, DAY0 + 1)


def test_event_exactly_at_a_strike_reaches_it(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    f, time, tenth = forecaster
    t, m = with_event(time, tenth, DAY0 + 1 / 24, 60)
    reached = f.chance(t, m, DAY0, DAY0 + 12 / 24)[1]
    assert reached.tolist() == (STRIKES <= 60).tolist()


def test_window_runs_from_the_cut_to_the_end_of_the_day(
    forecaster: tuple[Forecaster, np.ndarray, np.ndarray],
) -> None:
    """Rebuilt by hand from the window equation: 19 hours from 05:00 for a forecast at 06:00."""
    f, time, tenth = forecaster
    q, law = f.model.params, f.model.law
    for hour in (6, 12, 18):
        start = DAY0 + (hour - 1) / 24
        seen = time < start
        window = solve(q, law, (24 - hour + 1) / 24, below(law, STRIKES))
        state = states(q, time[seen], tenth[seen] / 10 - LOW, np.array([start]))
        expected = 1 - np.exp(window.log_none(state))[0]
        got = f.chance(time, tenth, DAY0, DAY0 + hour / 24)[0]
        assert got == pytest.approx(expected, rel=1e-9)
