"""The numbers of Part B on an invented table whose answers are known."""

import numpy as np
import part_b
import pytest

from quakeprices.catalog import day
from quakeprices.daily import STRIKES, fit_before
from quakeprices.etas import Params
from quakeprices.intraday import DELAY, Forecaster
from quakeprices.magnitudes import Tapered
from quakeprices.market import Hours, Market, Quote
from quakeprices.simulate import simulate
from quakeprices.versions import Event, Version

DAYS = 40


def table(chance: np.ndarray, half_spread: int, yes: np.ndarray) -> part_b.Table:
    """Quotes centred on ``chance`` (whole units), so the mid is the chance itself."""
    quotes: list[list[Quote | str]] = [
        [Quote(round(c * 10_000) - half_spread, round(c * 10_000) + half_spread) for c in row]
        for row in chance
    ]
    exact = np.array([[q.mid for q in row] for row in quotes])  # type: ignore[union-attr]
    none = np.zeros(chance.shape, bool)
    return part_b.Table(
        0, quotes, yes, {"model": exact, "download": exact}, {"model": none, "download": none}
    )


@pytest.fixture
def same() -> part_b.Table:
    rng = np.random.default_rng(0)
    chance = np.sort(rng.uniform(0.02, 0.9, (DAYS, len(STRIKES))), axis=1)[:, ::-1]
    return table(chance, 200, (rng.random((DAYS, len(STRIKES))) < chance).astype(int))


def test_a_forecast_equal_to_the_mid_scores_zero_and_never_trades(same: part_b.Table) -> None:
    s = part_b.score(same, "model")
    assert s["model_minus_mid_per_day"]["value"] == 0
    assert s["strikes_counted"] == DAYS * len(STRIKES)
    assert part_b.gap(same)["pooled"]["value"] == pytest.approx(0, abs=1e-12)
    p = part_b.profit(same, 0.0)
    assert p["trades"] == 0 and p["total"] == 0
    assert part_b.shape(same)["mid_rises"] == 0


def test_a_known_edge_is_found(same: part_b.Table) -> None:
    """Give the model the outcome: it buys every strike on the right side and gains a known sum."""
    sure = np.where(same.yes == 1, 0.999, 0.001)
    same.chance["model"] = sure
    p = part_b.profit(same, 0.02)
    assert p["won"] == p["trades"] > 0.9 * DAYS * len(STRIKES)
    expected, count = 0.0, 0
    for d in range(DAYS):
        for k in range(len(STRIKES)):
            q = same.quote[d][k]
            assert isinstance(q, Quote)
            trade = part_b.decide(sure[d, k], q, 0.02)
            if trade is not None:  # not when the price leaves no room, e.g. No at $1
                expected += trade.profit(bool(same.yes[d, k]))
                count += 1
    assert p["trades"] == count
    assert p["total"] == pytest.approx(expected)
    assert p["per_day"]["value"] == pytest.approx(expected / DAYS)
    assert part_b.score(same, "model")["model_minus_mid_per_day"]["low"] > 0
    gaps = part_b.gap(same)["by_strike"]
    for k, row in enumerate(gaps):
        seen = same.yes[:, k] == 1
        assert row["mid_minus_model"]["value"] == pytest.approx(
            (same.mid()[:, k] - sure[:, k]).mean()
        )
        assert row["share_settled_yes"] == pytest.approx(seen.mean())


def test_left_out_strikes_are_counted_by_reason(same: part_b.Table) -> None:
    same.quote[0][0] = "no bid"
    same.quote[1][3] = "closed"
    same.yes[2, 2] = -1
    same.reached["model"][3, 0] = True
    assert part_b.left_out(same) == {
        "no bid": 1,
        "closed": 1,
        "no settlement": 1,
        "already reached by a known event": 1,
    }
    assert part_b.score(same, "model")["strikes_counted"] == DAYS * len(STRIKES) - 4


def test_a_rising_mid_is_counted(same: part_b.Table) -> None:
    same.quote[5][4] = Quote(9000, 9100)
    shape = part_b.shape(same)
    assert shape["mid_rises"] == 1 and shape["days_with_a_rise"] == 1


def test_table_uses_the_public_history_for_the_model_and_the_download_for_its_variant() -> None:
    """``build`` on one invented day: each chance equals a direct call with the right history."""
    start = day("2026-10-10")
    truth = Params(mu=1.0, k=0.02, alpha=1.5, c=0.02, p=1.2)
    time, tenth = simulate(
        truth, Tapered(1.0, 8.5, 5.0), day("2016-01-01"), start + 1, np.random.default_rng(9)
    )
    model = fit_before(time, tenth, day("2026-01-01"))
    # One recent event whose magnitude was first 7.5 and later 5.5: public at the moment, it is 7.5.
    origin = start - 0.5
    early = Version(origin + 0.01, origin + 0.01, "us", "a", 1.0, False, origin, 7.5)
    late = Version(start + 3, start + 3, "us", "a", 1.0, False, origin, 5.5)
    old = time < part_b.FIRST_VERSIONS
    t = np.sort(np.append(time[old], origin))
    m = np.append(tenth[old], 55)[np.argsort(np.append(time[old], origin), kind="stable")]
    history = part_b.History(t, m, [Event("x", (early, late))], [])
    pt, pm = history.public(start)
    assert pm[pt == origin].tolist() == [75]
    assert np.array_equal(pt[pt < part_b.FIRST_VERSIONS], time[old])

    hours = Hours(np.array([int(start * 86400)]), np.array([3000]), np.array([3500]), 0, 0)
    grid = [[Market(f"T{s}", "E", start, int(s), 0, 10**12, 10**12, "no", "0.0000", 0.0)
             for s in STRIKES]]  # fmt: skip
    yes = np.zeros((1, len(STRIKES)), int)
    f = Forecaster(model)
    table = part_b.build(
        0, np.array([start]), grid, {g.ticker: hours for g in grid[0]}, history, f, yes
    )
    assert np.array_equal(table.chance["model"][0], f.chance(pt, pm, start, start)[0])
    assert np.array_equal(table.chance["download"][0], f.chance(t, m, start, start)[0])
    assert np.array_equal(table.chance["no_cut"][0], f.chance(pt, pm, start, start, 0.0)[0])
    assert table.chance["model"][0][0] > table.chance["download"][0][0]  # the 7.5 counts
    assert DELAY == 1 / 24
