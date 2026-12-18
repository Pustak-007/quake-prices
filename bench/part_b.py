"""Part B of docs/evaluation-rule.md: daily forecasts against the market's prices, run once.

    python bench/part_b.py DATA/kalshi DATA/usgs DATA/versions results/part_b.json paper/figures

Every choice is fixed in the rule ("Part B" and the entries under "Changes" marked "before any price
was compared"). The output holds derived numbers, plus a small sample: the quotes of the monthly
and yearly ladders at one moment each. No daily quote, candle or trade is written out.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import zlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quakeprices import periods
from quakeprices.catalog import DAY, day, distance_km, load, tenths
from quakeprices.daily import (
    LAW_START,
    LOW,
    STRIKES,
    Model,
    fit_before,
    poisson,
    recent_rate,
    shares,
)
from quakeprices.fetch.archive import Archive
from quakeprices.forecast import below, solve, states
from quakeprices.intraday import DELAY, Forecaster, pooled_interval, ratio_interval
from quakeprices.magnitudes import fit_plain, fit_tapered, histogram
from quakeprices.market import (
    UNIT,
    Hours,
    Market,
    Quote,
    Trade,
    decide,
    iso_day,
    listing,
    load_hours,
    log_score,
    quote_at,
    settled_yes,
)
from quakeprices.score import daily_largest, mean_interval
from quakeprices.versions import Event, has_twin, known, load_deleted, load_events

END = day("2026-12-17")  # the market period ends with 16 December
FIRST_VERSIONS = day("2026-08-25")
FIT_DAY = day("2026-01-01")
HOURS = (0, 6, 12, 18)
MARGIN = 0.02
MARGINS = (0.0, 0.05)
BLOCK, DRAWS = 7.0, 10_000
PAST_DAYS = 3650
INK, MUTED, GRID, BLUE, ORANGE, GREEN = (
    "#191919",
    "#666666",
    "#e3e3e3",
    "#257de0",
    "#f47230",
    "#2f9e44",
)


@dataclasses.dataclass
class History:
    """The catalogue as the forecaster may see it: download, or magnitudes public at a moment."""

    time: np.ndarray  # download, M5.0+, ascending
    tenth: np.ndarray
    events: list[Event]
    phantom: list[Any]

    def public(self, moment: float) -> tuple[np.ndarray, np.ndarray]:
        old = self.time < FIRST_VERSIONS
        t, m = known(self.events, self.phantom, moment, LOW)
        return np.append(self.time[old], t), np.append(self.tenth[old], m)


@dataclasses.dataclass
class Table:
    """One moment of every day: quotes, settlements and chances, days x strikes."""

    hour: float
    quote: list[list[Quote | str]]
    yes: np.ndarray  # 1 yes, 0 no, -1 not settled
    chance: dict[str, np.ndarray]
    reached: dict[str, np.ndarray]

    def quoted(self) -> np.ndarray:
        return np.array([[isinstance(q, Quote) for q in row] for row in self.quote])

    def counted(self, variant: str = "model") -> np.ndarray:
        return self.quoted() & (self.yes >= 0) & ~self.reached[variant]

    def side(self, name: str) -> np.ndarray:
        """Bid or ask in dollars, NaN where there is no quote."""
        return np.array(
            [
                [getattr(q, name) / UNIT if isinstance(q, Quote) else np.nan for q in r]
                for r in self.quote
            ]
        )

    def mid(self) -> np.ndarray:
        return np.array(
            [[q.mid if isinstance(q, Quote) else np.nan for q in r] for r in self.quote]
        )


def score(table: Table, variant: str) -> dict[str, Any]:
    """Number 1: per day, the sum over counted strikes of log(forecast) - log(mid)."""
    counted = table.counted(variant)
    yes = table.yes == 1
    mid = np.where(counted, table.mid(), 0.5)
    model = np.where(counted, table.chance[variant], 0.5)
    diff = np.where(counted, log_score(model, yes) - log_score(mid, yes), 0.0)
    has = counted.any(axis=1)
    per_strike = []
    for k, s in enumerate(STRIKES):
        row: dict[str, Any] = {"strike": s / 10, "days": int(counted[:, k].sum())}
        if counted[:, k].any():
            row["mean"] = asdict(ratio_interval(diff[:, k], counted[:, k], BLOCK, DRAWS))
        per_strike.append(row)
    return {
        "days_with_a_counted_strike": int(has.sum()),
        "strikes_counted": int(counted.sum()),
        "model_minus_mid_per_day": asdict(ratio_interval(diff.sum(axis=1), has, BLOCK, DRAWS)),
        "model_log_score_per_day": float(
            np.where(counted, log_score(model, yes), 0).sum(axis=1)[has].mean()
        ),
        "mid_log_score_per_day": float(
            np.where(counted, log_score(mid, yes), 0).sum(axis=1)[has].mean()
        ),
        "days_model_better": int(np.sum(diff.sum(axis=1)[has] > 0)),
        "by_strike": per_strike,
        "_series": diff.sum(axis=1),
    }


def gap(table: Table, variant: str = "model") -> dict[str, Any]:
    """Number 2: mid minus forecast, per strike and pooled."""
    counted = table.counted(variant)
    value = np.where(counted, table.mid() - table.chance[variant], 0.0)
    rows = []
    for k, s in enumerate(STRIKES):
        row: dict[str, Any] = {"strike": s / 10, "days": int(counted[:, k].sum())}
        if counted[:, k].any():
            row["mid_minus_model"] = asdict(
                ratio_interval(value[:, k], counted[:, k], BLOCK, DRAWS)
            )
            row["mean_mid"] = float(table.mid()[:, k][counted[:, k]].mean())
            row["mean_model"] = float(table.chance[variant][:, k][counted[:, k]].mean())
            row["share_settled_yes"] = float((table.yes[:, k] == 1)[counted[:, k]].mean())
            # Added after the review: where the forecast lies between the quotes.
            bid, ask = (
                table.side("bid")[:, k][counted[:, k]],
                table.side("ask")[:, k][counted[:, k]],
            )
            model = table.chance[variant][:, k][counted[:, k]]
            row["mean_bid"], row["mean_ask"] = float(bid.mean()), float(ask.mean())
            row["share_model_inside_the_quotes"] = float(np.mean((bid <= model) & (model <= ask)))
            row["share_model_below_the_bid"] = float(np.mean(model < bid))
        rows.append(row)
    pooled = pooled_interval(value.sum(axis=1), counted.sum(axis=1), BLOCK, DRAWS)
    half = np.where(counted, (table.side("ask") - table.side("bid")) / 2, 0.0)
    return {
        "by_strike": rows,
        "pooled": asdict(pooled),
        "mean_half_spread": float(half.sum() / counted.sum()),  # added after the review
    }


def profit(
    table: Table, margin: float, chance: np.ndarray | None = None, counted: np.ndarray | None = None
) -> dict[str, Any]:
    """Number 3: a contract per strike if forecast - price - fee > margin, held to settlement."""
    chance = table.chance["model"] if chance is None else chance
    counted = table.counted() if counted is None else counted
    days = len(table.yes)
    daily = np.zeros(days)
    trades: list[tuple[int, int, Trade, float]] = []
    for d in range(days):
        for k in range(len(STRIKES)):
            quote = table.quote[d][k]
            if not counted[d, k] or not isinstance(quote, Quote):
                continue
            trade = decide(float(chance[d, k]), quote, margin)
            if trade is not None:
                gain = trade.profit(bool(table.yes[d, k] == 1))
                trades.append((d, k, trade, gain))
                daily[d] += gain
    by_strike = []
    for k, s in enumerate(STRIKES):
        mine = [t for t in trades if t[1] == k]
        by_strike.append(
            {
                "strike": s / 10,
                "trades": len(mine),
                "yes": sum(t[2].yes_side for t in mine),
                "total": float(sum(t[3] for t in mine)),
                "mean": float(np.mean([t[3] for t in mine])) if mine else None,
            }
        )
    fees = sum(t[2].fee for t in trades) / 100
    return {
        "margin": margin,
        "trades": len(trades),
        "yes_trades": sum(t[2].yes_side for t in trades),
        "won": sum(t[3] > 0 for t in trades),
        "days_with_a_trade": len({t[0] for t in trades}),
        "total": float(daily.sum()),
        "fees_paid": fees,
        "per_day": asdict(mean_interval(daily, BLOCK, DRAWS)),
        "yes_side_total": float(sum(t[3] for t in trades if t[2].yes_side)),
        "no_side_total": float(sum(t[3] for t in trades if not t[2].yes_side)),
        "by_strike": by_strike,
        "_series": daily,
    }


def left_out(table: Table) -> dict[str, int]:
    reasons: Counter[str] = Counter()
    for d, row in enumerate(table.quote):
        for k, q in enumerate(row):
            if isinstance(q, str):
                reasons[q] += 1
            elif table.yes[d, k] < 0:
                reasons["no settlement"] += 1
            elif table.reached["model"][d, k]:
                reasons["already reached by a known event"] += 1
    return dict(reasons)


def shape(table: Table) -> dict[str, Any]:
    """Mids that do not fall from one counted strike to the next, and spreads."""
    counted, mid = table.counted(), table.mid()
    pairs = counted[:, :-1] & counted[:, 1:]
    up = pairs & (mid[:, 1:] > mid[:, :-1])
    flat = pairs & (mid[:, 1:] == mid[:, :-1])
    spread = (
        np.array(
            [[q.ask - q.bid if isinstance(q, Quote) else -1 for q in row] for row in table.quote]
        )
        / UNIT
    )
    return {
        "neighbour_pairs": int(pairs.sum()),
        "mid_rises": int(up.sum()),
        "mid_equal": int(flat.sum()),
        "days_with_a_rise": int(up.any(axis=1).sum()),
        "spread": [
            {
                "strike": s / 10,
                "median": float(np.median(spread[counted[:, k], k]))
                if counted[:, k].any()
                else None,
                "mean": float(spread[counted[:, k], k].mean()) if counted[:, k].any() else None,
            }
            for k, s in enumerate(STRIKES)
        ],
    }


def build(
    hour: float, days: np.ndarray, grid: list[list[Market]], hours_of: dict[str, Hours],
    history: History, forecaster: Forecaster, yes: np.ndarray,
) -> Table:  # fmt: skip
    quotes, chance, reached = [], {v: [] for v in ("model", "download", "no_cut")}, {}
    hit: dict[str, list[np.ndarray]] = {v: [] for v in chance}
    for d, start in enumerate(days):
        moment = start + hour / 24
        second = round(moment * DAY)
        quotes.append([quote_at(hours_of[m.ticker], m, second) for m in grid[d]])
        public = history.public(moment)
        for name, (t, m), delay in (
            ("model", public, DELAY),
            ("download", (history.time, history.tenth), DELAY),
            ("no_cut", public, 0.0),
        ):
            c, r = forecaster.chance(t, m, start, moment, delay)
            chance[name].append(c)
            hit[name].append(r)
    for name in chance:
        reached[name] = np.array(hit[name])
    return Table(hour, quotes, yes, {k: np.array(v) for k, v in chance.items()}, reached)


def settlement_checks(
    days: np.ndarray, grid: list[list[Market]], yes: np.ndarray, history: History
) -> dict[str, Any]:
    """Settlements against the download and against the magnitudes public at the listed expiry."""
    largest = daily_largest(history.time, history.tenth, days[0], len(days))
    then = np.zeros(len(days), np.int64)
    for d, start in enumerate(days):
        expiry = grid[d][0].expected_expiry / DAY
        t, m = known(history.events, history.phantom, expiry, LOW)
        then[d] = daily_largest(t, m, start, 1)[0]
    rows: dict[str, list[dict[str, Any]]] = {"download": [], "public_at_expected_expiry": []}
    for name, size in (("download", largest), ("public_at_expected_expiry", then)):
        for d in range(len(days)):
            for k, s in enumerate(STRIKES):
                if yes[d, k] >= 0 and bool(yes[d, k]) != bool(size[d] >= s):
                    settled = "yes" if yes[d, k] else "no"
                    rows[name].append(
                        {"day": iso_day(days[d]), "strike": s / 10, "settled": settled,
                         "largest_there": size[d] / 10}
                    )  # fmt: skip
    ladder = yes.copy()
    rising = int(np.sum((ladder[:, 1:] == 1) & (ladder[:, :-1] == 0)))
    # Most markets close at 23:59:59, so "early" means a minute or more before the end of the day.
    early = sum(
        m.closed <= round((days[d] + 1) * DAY) - 60 for d in range(len(days)) for m in grid[d]
    )
    return {
        "disagree_with": rows,
        "yes_above_a_no_on_the_same_day": rising,
        "markets_closed_a_minute_or_more_before_the_end_of_their_day": int(early),
        "expected_expiry_hours_after_the_day": dict(
            Counter(
                str(round((grid[d][0].expected_expiry / DAY - days[d] - 1) * 24))
                for d in range(len(days))
            )
        ),
    }


def invented(market: Market) -> Hours:
    """Quotes for a dry run: random, hourly over the market's life. No stored price is read."""
    rng = np.random.default_rng(zlib.crc32(market.ticker.encode()))
    end = np.arange(-(-market.opened // 3600) * 3600, market.closed + 3600, 3600, dtype=np.int64)
    bid = rng.integers(1, 90, len(end)) * 100 * (rng.random(len(end)) > 0.05)
    return Hours(end, bid, bid + rng.integers(1, 6, len(end)) * 100, 0, 0)


def ladders(root: Path, history: History, model: Model, dry: bool = False) -> list[dict[str, Any]]:
    """Monthly and yearly events, described only: quotes, chances under three laws, settlements."""
    t, m = history.time, history.tenth
    counts = histogram(m[(t >= LAW_START) & (t < FIT_DAY)], LOW)
    laws = {"empirical": model.law, "plain": fit_plain(counts, LOW).law,
            "tapered": fit_tapered(counts, LOW).law}  # fmt: skip
    windows = {  # first day and end of each event's window
        "KXBIGGESTQUAKEMONTH-30NOV26": (day("2026-11-01"), day("2026-12-01")),
        "KXBIGGESTQUAKEMONTH-31DEC26": (day("2026-12-01"), day("2027-01-01")),
        "KXBIGGESTQUAKEY-2027": (day("2027-01-01"), day("2028-01-01")),
    }
    out = []
    for series in ("KXBIGGESTQUAKEMONTH", "KXBIGGESTQUAKEY"):
        markets = listing(root, series)
        for event in sorted({x.event for x in markets}):
            mine = sorted((x for x in markets if x.event == event), key=lambda x: x.strike)
            first, end = windows[event]
            moment = float(np.ceil(max(x.opened for x in mine) / DAY))
            pt, pm = history.public(moment)
            seen = pt < moment - DELAY
            pt, pm = pt[seen], pm[seen]
            strikes = np.array([x.strike for x in mine])
            begin = max(moment, first)
            length = end - begin if begin < end else 0.0
            note = "rest of the window"
            if first > moment:
                length, note = 365.0, "365 days from the moment, not the window"
            already = pm[pt >= first].max(initial=0) >= strikes
            chances = {}
            for name, law in laws.items():
                window = solve(model.params, law, length, below(law, strikes))
                none = np.exp(
                    window.log_none(states(model.params, pt, pm / 10 - LOW, np.array([moment])))
                )[0]
                chances[name] = np.where(already, 1.0, 1 - none).tolist()
            rows = []
            for i, x in enumerate(mine):
                h = invented(x) if dry else load_hours(root, x.ticker)
                q = quote_at(h, x, round(moment * DAY))
                rows.append(
                    {
                        "strike": x.strike / 10,
                        "mid": q.mid if isinstance(q, Quote) else q,
                        "spread": (q.ask - q.bid) / UNIT if isinstance(q, Quote) else None,
                        "model": {k: v[i] for k, v in chances.items()},
                        "settled": "dry run"
                        if dry
                        else {True: "yes", False: "no", None: x.result or "open"}[settled_yes(x)],
                        "volume": x.volume,
                    }
                )
            out.append({"event": event, "moment": iso_day(moment), "model_window": note,
                        "window_days": length, "strikes": rows})  # fmt: skip
    return out


def once(deleted: list[Any]) -> list[Any]:
    """Deleted events without a copy among the deleted events before them (100 s, 1,000 km)."""
    kept: list[Any] = []
    for x in sorted(deleted, key=lambda d: (d.time, d.id)):
        near = [
            k for k in kept
            if abs(k.time - x.time) * 86400 < 100
            and distance_km(np.array([k.lat]), np.array([k.lon]), x.lat, x.lon)[0] < 1000
        ]  # fmt: skip
        if not near:
            kept.append(x)
    return kept


def after_review(
    t0: Table, s0: dict[str, Any], days: np.ndarray, grid: list[list[Market]],
    hours_of: dict[str, Hours], single: History, forecaster: Forecaster, yes: np.ndarray,
    phantom: list[Any], kept: list[Any],
) -> dict[str, Any]:  # fmt: skip
    """Checks added after the hostile review, all results known. No choice of the rule changes."""
    daily = s0["_series"]
    window = np.convolve(daily, np.ones(10), mode="valid")
    first = int(np.argmax(window))
    once_table = build(0, days, grid, hours_of, single, forecaster, yes)
    no_bid = np.array([[q == "no bid" for q in row] for row in t0.quote])
    return {
        "score_total": float(daily.sum()),
        "largest_sum_over_10_days_in_a_row": float(window[first]),
        "those_10_days_start": iso_day(days[first]),
        "deleted_events_without_twin": [x.id for x in phantom],
        "kept_when_copies_among_deleted_count_once": [x.id for x in kept],
        "copies_counted_once": {
            "score": score(once_table, "model")["model_minus_mid_per_day"],
            "gap": gap(once_table)["pooled"],
            "profit": {k: v for k, v in profit(once_table, MARGIN).items() if k != "by_strike"},
        },
        "no_bid_at_00": {
            "strikes": int(no_bid.sum()),
            "settled_no": int(np.sum(no_bid & (yes == 0))),
            "at_7.0": int(no_bid[:, -1].sum()),
        },
    }


def plot(t0: Table, s: dict[str, Any], p: dict[str, Any], g: dict[str, Any], out: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)
    rows = [r for r in g["by_strike"] if r["days"]]
    x = np.array([r["strike"] for r in rows])
    axis = axes[0]
    axis.plot(x, [r["mean_mid"] for r in rows], "o-", color=BLUE, ms=4, lw=1.2, label="mid")
    axis.plot(x, [r["mean_model"] for r in rows], "s-", color=ORANGE, ms=4, lw=1.2, label="model")
    axis.plot(x, [r["share_settled_yes"] for r in rows], "^", color=INK, ms=5, label="settled Yes")
    axis.set_yscale("log")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Mean over counted days, 00:00 UTC", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("strike", color=MUTED)
    days = np.arange(len(t0.yes))
    axis = axes[1]
    axis.plot(days, np.cumsum(s["_series"]), color=BLUE, lw=1.2)
    axis.axhline(0, color=MUTED, lw=0.8)
    axis.set_title("Summed log score, model minus mid", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("day from 2 September 2026", color=MUTED)
    axis = axes[2]
    axis.plot(days, np.cumsum(p["_series"]), color=GREEN, lw=1.2)
    axis.axhline(0, color=MUTED, lw=0.8)
    axis.set_title("Summed profit, one contract per signal ($)", loc="left", color=INK, fontsize=10)
    axis.set_xlabel("day from 2 September 2026", color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)


def clean(value: Any) -> Any:
    """Drops the series kept for the figure."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def main(root: Path, usgs: Path, versions: Path, out: Path, figures: Path, dry: bool) -> None:
    """``dry``: invented quotes and settlements, to run every line before the real run."""
    bad = Archive(root).verify()
    if bad:
        raise SystemExit(f"{len(bad)} stored market files differ from their checksums")
    days = np.arange(periods.MARKET_START, END)
    markets = [x for x in listing(root) if periods.MARKET_START <= x.day < END]
    grid = [sorted((x for x in markets if x.day == d), key=lambda x: x.strike) for d in days]
    if any([x.strike for x in row] != STRIKES.tolist() for row in grid):
        raise SystemExit("a day without its ten strikes")
    if dry:
        hours_of = {x.ticker: invented(x) for x in markets}
        top = np.random.default_rng(1).choice(np.arange(48, 76), len(days))
        yes = (top[:, None] >= STRIKES).astype(int)
    else:
        hours_of = {x.ticker: load_hours(root, x.ticker) for x in markets}
        yes = np.array([[{True: 1, False: 0, None: -1}[settled_yes(x)] for x in r] for r in grid])

    catalog = load(usgs)[0].before(END)
    whole = catalog.at_least(LOW)
    time, tenth = whole.time, tenths(whole.mag)
    model = fit_before(time, tenth, FIT_DAY)
    events = load_events(versions)
    recent = catalog.since(FIRST_VERSIONS)
    phantom = [x for x in load_deleted(versions) if not has_twin(x, recent)]
    single = once(phantom)  # after the review: deleted events that are copies of each other
    history = History(time, tenth, events, phantom)
    forecaster = Forecaster(model)

    tables = {h: build(h, days, grid, hours_of, history, forecaster, yes) for h in HOURS}
    t0 = tables[0]
    cut = days - DELAY
    b2 = 1 - np.array([poisson(model, recent_rate(time[time < c], np.array([c])))[0] for c in cut])
    b3 = 1 - shares(daily_largest(time, tenth, FIT_DAY - PAST_DAYS, PAST_DAYS))
    t0.chance |= {"B2": b2, "B3": np.tile(b3, (len(days), 1))}
    t0.reached |= {"B2": t0.reached["model"], "B3": t0.reached["model"]}

    later = Table(1, build(1, days, grid, hours_of, history, forecaster, yes).quote, yes,
                  t0.chance, t0.reached)  # fmt: skip
    s0 = score(t0, "model")
    g0 = gap(t0)
    p0 = profit(t0, MARGIN)
    result: dict[str, Any] = {
        "days": len(days),
        "first": iso_day(days[0]),
        "last": iso_day(days[-1]),
        "markets": len(markets),
        "model_fit_day": iso_day(FIT_DAY),
        "data": {
            "bad_files": 0,
            "hour_candles": int(sum(len(h.end) for h in hours_of.values())),
            "candles_stored_twice": int(sum(h.repeated for h in hours_of.values())),
            "quotes_not_whole_cents": int(sum(h.off_cent for h in hours_of.values())),
            "not_settled": [
                {"day": iso_day(days[d]), "strike": STRIKES[k] / 10}
                for d, k in np.argwhere(yes < 0)
            ],
            "settled_yes": int(np.sum(yes == 1)),
            "days_with_a_yes": int(np.sum((yes == 1).any(axis=1))),
            "deleted_events_without_twin": len(phantom),
        },
        "settlement": settlement_checks(days, grid, yes, history),
        "at_00": {
            "left_out": left_out(t0),
            "days_without_a_counted_strike": [
                iso_day(days[d]) for d in np.flatnonzero(~t0.counted().any(axis=1))
            ],
            "score": s0,
            "score_variants": {v: score(t0, v) for v in ("download", "no_cut", "B2", "B3")},
            "gap": g0,
            "gap_download": gap(t0, "download"),
            "profit": p0,
            "profit_margins": [profit(t0, m) for m in MARGINS],
            "profit_download": profit(t0, MARGIN, t0.chance["download"], t0.counted("download")),
            "profit_quotes_one_hour_later": profit(
                later, MARGIN, t0.chance["model"], later.counted()
            ),
            "left_out_one_hour_later": left_out(later),
            "shape": shape(t0),
            "model_change_from_magnitudes": float(
                np.abs(t0.chance["model"] - t0.chance["download"]).max()
            ),
        },
        "secondary": [
            {
                "hour": h,
                "left_out": left_out(tables[h]),
                "reached_and_settled_yes": int(np.sum(tables[h].reached["model"] & (yes == 1))),
                "reached": int(tables[h].reached["model"].sum()),
                "score": score(tables[h], "model"),
                "gap": gap(tables[h]),
                "profit": profit(tables[h], MARGIN),
            }
            for h in HOURS[1:]
        ],
        "ladders": ladders(root, history, model, dry),
        "after_review": after_review(
            t0,
            s0,
            days,
            grid,
            hours_of,
            History(time, tenth, events, single),
            forecaster,
            yes,
            phantom,
            single,
        ),
        "dry_run": dry,
    }
    plot(t0, s0, p0, g0, figures / "part-b.png")
    out.write_text(json.dumps(clean(result), indent=1) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), dry=sys.argv[6:] == ["dry"])
