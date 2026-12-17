"""Markets, candles and trades of Kalshi's earthquake series (public endpoints, no account).

https://docs.kalshi.com. Markets settled before a moving cutoff live under ``/historical``; around
the cutoff a market is listed in both places. Listings and the data of markets that still trade
change, so they are stored in a folder named after the day of the download. Candles and trades of
finished markets are stored once.

Settlement results are part of the listings. Nothing here prints them.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from .archive import Archive

API = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = ("KXBIGGESTQUAKE", "KXBIGGESTQUAKEMONTH", "KXBIGGESTQUAKEY")
MINUTE, HOUR = 1, 60
DOCUMENTS = (
    "https://assets.kalshi.com/contract_terms/BIGGESTQUAKE.pdf",
    "https://assets.kalshi.com/regulatory/product-certifications/BIGGESTQUAKE.pdf",
)
CHUNK = 4800  # candles per request; the service refuses more than 5,000


def seconds(text: str) -> int:
    return int(datetime.fromisoformat(text).timestamp())


def pages(archive: Archive, name: str, url: str, params: dict[str, str], key: str) -> list[Any]:
    """All items of a listing that is cut into pages by a cursor."""
    items: list[Any] = []
    cursor = ""
    for page in range(1000):
        more = {"cursor": cursor} if cursor else {}
        body = json.loads(archive.get(f"{name}.p{page}.json", url, {**params, **more}))
        items += body[key]
        cursor = body.get("cursor") or ""
        if not cursor:
            return items
    raise RuntimeError(f"{name}: the listing does not end")


def listing(archive: Archive, series: str, day: str) -> list[dict[str, Any]]:
    """Every market of a series, each once, with the endpoint that serves it under ``_source``."""
    folder = f"kalshi/{day}/{series}"
    archive.get(f"{folder}/series.json", f"{API}/series/{series}")
    markets: dict[str, dict[str, Any]] = {}
    for source, path in (("historical", "/historical/markets"), ("live", "/markets")):
        query = {"series_ticker": series, "limit": "1000"}
        for market in pages(archive, f"{folder}/{source}", API + path, query, "markets"):
            markets[market["ticker"]] = {**market, "_source": source}  # live wins in the overlap
    events = pages(
        archive,
        f"{folder}/events",
        f"{API}/events",
        {"series_ticker": series, "limit": "200"},
        "events",
    )
    listed = {event["event_ticker"] for event in events}
    found = {market["event_ticker"] for market in markets.values()}
    if listed != found:
        raise RuntimeError(f"{series}: events without markets or the reverse: {listed ^ found}")
    return list(markets.values())


def spans(start: int, end: int, minutes: int) -> Iterator[tuple[int, int]]:
    step = CHUNK * minutes * 60
    while start < end:
        yield start, min(start + step, end)
        start += step


def history(archive: Archive, market: dict[str, Any], minutes: int, day: str) -> None:
    """Candles of one market over its whole life."""
    ticker, series = market["ticker"], market["event_ticker"].split("-")[0]
    done = market["status"] in ("finalized", "settled", "determined")
    folder = "kalshi/candles" if done else f"kalshi/{day}/candles"
    base = "/historical" if market["_source"] == "historical" else f"/series/{series}"
    start, end = seconds(market["open_time"]) - 3600, seconds(market["close_time"]) + 3600
    for first, last in spans(start, end, minutes):
        archive.get(
            f"{folder}/{ticker}.{minutes}m.{first}.json",
            f"{API}{base}/markets/{ticker}/candlesticks",
            {"start_ts": str(first), "end_ts": str(last), "period_interval": str(minutes)},
        )


def cutoff(archive: Archive, day: str) -> int:
    """Trades before this moment are served by ``/historical`` only, whatever the market."""
    body = archive.get(f"kalshi/{day}/cutoff.json", f"{API}/historical/cutoff")
    return seconds(json.loads(body)["trades_created_ts"])


def trades(archive: Archive, market: dict[str, Any], day: str) -> None:
    """Trades from the endpoint of the market, and the older ones of a market across the cutoff.

    The live endpoint does not say that it leaves out older trades: its list is just shorter.
    """
    ticker = market["ticker"]
    done = market["status"] in ("finalized", "settled", "determined")
    folder = "kalshi/trades" if done else f"kalshi/{day}/trades"
    query = {"ticker": ticker, "limit": "1000"}
    old = market["_source"] == "historical"
    path = "/historical/trades" if old else "/markets/trades"
    pages(archive, f"{folder}/{ticker}", API + path, query, "trades")
    if not old and seconds(market["open_time"]) < cutoff(archive, day):
        pages(archive, f"{folder}/{ticker}.old", f"{API}/historical/trades", query, "trades")


def fetch(archive: Archive, day: str) -> dict[str, int]:
    """Everything for all series. Minute candles only where a market lives for days, not months."""
    totals = {"markets": 0}
    for url in DOCUMENTS:
        archive.get(f"kalshi/{day}/{'-'.join(url.split('/')[-2:])}", url)
    for series in SERIES:
        for market in listing(archive, series, day):
            totals["markets"] += 1
            life = seconds(market["close_time"]) - seconds(market["open_time"])
            history(archive, market, HOUR, day)
            if life < 7 * 86400:
                history(archive, market, MINUTE, day)
            trades(archive, market, day)
    return totals
