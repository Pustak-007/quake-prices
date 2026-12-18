"""The daily market as stored: listings, hourly quotes, settlements, the taker fee and a trade.

Part B of ``docs/evaluation-rule.md`` compares forecasts with these prices. Everything here reads
the stored responses only (``Archive.read``), never the network, and nothing prints a price or a
result.

Prices are whole numbers of ten-thousandths of a dollar (``UNIT`` to the dollar), because the venue
sends them as strings with four decimals. Then the fee, which is rounded up to a cent, can be
computed with integers and no float can push it across a cent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import DAY, day, tenths
from .fetch.archive import Archive

UNIT = 10_000  # price units per dollar
CENT = UNIT // 100
LOWEST_BID = CENT  # a strike counts if the bid is at least $0.01 ...
HIGHEST_ASK = UNIT - CENT  # ... and the ask at most $0.99
SERIES = "KXBIGGESTQUAKE"
LISTED = "2026-12-17"  # the folder of the listings, named after the day of the download


def units(text: str | None) -> int:
    """A price string such as "0.0500" in units, exactly; a missing price is -1."""
    if text is None:
        return -1
    whole, _, part = text.partition(".")
    if len(part) > 4:
        raise ValueError(f"more than four decimals: {text!r}")
    return int(whole) * UNIT + int(part.ljust(4, "0"))


def fee_cents(price: int, contracts: int = 1) -> int:
    """Taker fee 0.07 n P (1 - P), rounded up to a whole cent. ``price`` in units.

    In cents that is 7 n p (UNIT - p) / 10**8 with p in units; integer division rounds it up.
    """
    if not 0 <= price <= UNIT:
        raise ValueError("a price lies between $0 and $1")
    return -(-7 * contracts * price * (UNIT - price) // 10**8)


@dataclass(frozen=True)
class Market:
    ticker: str
    event: str
    day: float  # start of the event's UTC day, days since 1970 (daily markets only)
    strike: int  # tenths
    opened: int  # seconds since 1970
    closed: int
    expected_expiry: int
    result: str
    value: str | None  # settlement_value_dollars
    volume: float


def seconds(text: str) -> int:
    return int(datetime.fromisoformat(text).timestamp())


def event_day(event: str) -> float:
    """``KXBIGGESTQUAKE-01DEC26`` -> the start of 2026-12-01 UTC; NaN for other event names."""
    code = event.split("-")[1]
    if len(code) != 7:
        return np.nan
    found = datetime.strptime(code, "%d%b%y").replace(tzinfo=UTC)
    return day(f"{found:%Y-%m-%d}")


def strike_of(market: dict[str, Any]) -> int:
    """The strike in tenths. The ticker's suffix and ``floor_strike`` must agree."""
    by_name = int(tenths(np.array([float(market["ticker"].split("-")[-1])]))[0])
    by_field = int(tenths(np.array([float(market["floor_strike"])]))[0])
    if by_name != by_field:
        raise ValueError(f"{market['ticker']}: strike {by_field / 10} in the listing")
    return by_name


def listing(root: Path, series: str = SERIES, listed: str = LISTED) -> list[Market]:
    """Every market of a series, once; where both endpoints list one, the live copy wins."""
    archive = Archive(root)
    folder = root / "kalshi" / listed / series
    raw: dict[str, dict[str, Any]] = {}
    for source in ("historical", "live"):
        for path in sorted(folder.glob(f"{source}.p*.json.gz")):
            name = str(path.relative_to(root))[:-3]
            for market in json.loads(archive.read(name))["markets"]:
                raw[market["ticker"]] = market
    return [
        Market(
            ticker=m["ticker"],
            event=m["event_ticker"],
            day=event_day(m["event_ticker"]) if series == SERIES else np.nan,
            strike=strike_of(m),
            opened=seconds(m["open_time"]),
            closed=seconds(m["close_time"]),
            expected_expiry=seconds(m["expected_expiration_time"]),
            result=m["result"],
            value=m.get("settlement_value_dollars"),
            volume=float(m.get("volume_fp") or m.get("volume") or 0),
        )
        for m in raw.values()
    ]


def settled_yes(market: Market) -> bool | None:
    """True or False from ``result``; None if it is not "yes"/"no" or disagrees with the value."""
    if market.result not in ("yes", "no"):
        return None
    if market.value is None or units(market.value) != UNIT * (market.result == "yes"):
        return None
    return market.result == "yes"


@dataclass(frozen=True)
class Hours:
    """Hourly candles of one market: the end of each hour and its closing bid and ask, in units."""

    end: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    repeated: int  # candles stored twice with the same content
    off_cent: int  # quotes that are not whole cents


def side(candle: dict[str, Any], name: str) -> int:
    quote = candle[name]
    return units(quote["close_dollars"] if "close_dollars" in quote else quote.get("close"))


def hours(candles: list[dict[str, Any]]) -> Hours:
    """Sorted by end, each end once. Two different candles for one hour are an error."""
    seen: dict[int, tuple[int, int]] = {}
    repeated = 0
    for c in candles:
        quote = (side(c, "yes_bid"), side(c, "yes_ask"))
        when = int(c["end_period_ts"])
        if when in seen:
            if seen[when] != quote:
                raise ValueError(f"two different candles end at {when}")
            repeated += 1
        seen[when] = quote
    end = np.array(sorted(seen), dtype=np.int64)
    bid = np.array([seen[e][0] for e in end], dtype=np.int64)
    ask = np.array([seen[e][1] for e in end], dtype=np.int64)
    quoted = np.concatenate([bid[bid >= 0], ask[ask >= 0]])
    return Hours(end, bid, ask, repeated, int(np.sum(quoted % CENT != 0)))


def load_hours(root: Path, ticker: str, listed: str = LISTED) -> Hours:
    archive = Archive(root)
    files = sorted((root / "kalshi" / "candles").glob(f"{ticker}.60m.*.json.gz"))
    files += sorted((root / "kalshi" / listed / "candles").glob(f"{ticker}.60m.*.json.gz"))
    candles = []
    for path in files:
        candles += json.loads(archive.read(str(path.relative_to(root))[:-3]))["candlesticks"]
    return hours(candles)


@dataclass(frozen=True)
class Quote:
    bid: int
    ask: int

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2 / UNIT


def quote_at(h: Hours, market: Market, moment: int) -> Quote | str:
    """The quote at ``moment`` (seconds), or the reason why the strike does not count.

    An hour without a candle is an hour in which the quote did not change (rule, "Changes"), so
    the quote is the close of the last candle that ended at or before the moment.
    """
    if market.closed <= moment:
        return "closed"
    if market.opened >= moment:
        return "not open"
    last = int(np.searchsorted(h.end, moment, side="right")) - 1
    if last < 0:
        return "no candle"
    bid, ask = int(h.bid[last]), int(h.ask[last])
    if bid < LOWEST_BID:
        return "no bid"
    if ask > HIGHEST_ASK or ask < 0:
        return "no ask"
    if bid >= ask:
        return "bid not below ask"
    return Quote(bid, ask)


def log_score(chance: np.ndarray, yes: np.ndarray) -> np.ndarray:
    """Log of the chance given to what happened, per strike."""
    with np.errstate(divide="ignore"):
        result: np.ndarray = np.where(yes, np.log(chance), np.log1p(-chance))
    return result


@dataclass(frozen=True)
class Trade:
    """One contract bought at ``price`` (units) on side Yes or No, held to settlement."""

    yes_side: bool
    price: int
    fee: int  # cents

    def profit(self, settled_yes: bool) -> float:
        """Dollars: $1 to the winning side, minus the price and the fee."""
        won = settled_yes == self.yes_side
        return float(won) - self.price / UNIT - self.fee / 100


def decide(chance: float, quote: Quote, margin: float) -> Trade | None:
    """Buy Yes at the ask if chance - ask - fee > margin, else No at 1 - bid by the same rule.

    Price, fee and margin are added as whole units, so only the chance is a float.
    """
    extra = round(margin * UNIT)
    fee = fee_cents(quote.ask)
    if chance * UNIT > quote.ask + fee * CENT + extra:
        return Trade(True, quote.ask, fee)
    price = UNIT - quote.bid
    fee = fee_cents(price)
    if (1 - chance) * UNIT > price + fee * CENT + extra:
        return Trade(False, price, fee)
    return None


def iso_day(moment: float) -> str:
    return f"{datetime.fromtimestamp(moment * DAY, UTC):%Y-%m-%d}"
