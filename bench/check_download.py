"""Is the stored market data complete and consistent? Counts only: no price or result is printed.

    python bench/check_download.py KALSHI 2026-12-17 results/download.json

Compares candles and trades with the venue's own totals per market, looks for gaps and repeats, and
checks every file against its logged checksum. ``volume_differs`` counts markets whose traded
volume from the stored trades is not the volume in the listing.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from quakeprices.fetch import kalshi
from quakeprices.fetch.archive import Archive


def volume(item: dict[str, Any], *names: str) -> float:
    for name in names:
        if item.get(name) is not None:
            return float(item[name])
    raise KeyError(names)


def stored(archive: Archive, folder: str, ticker: str, kind: str) -> list[Any]:
    """Items of all files of one market. Trades from both endpoints can repeat each other."""
    key = "trades" if kind == "p" else "candlesticks"
    files = sorted(archive.root.glob(f"{folder}/{ticker}.{kind}*.json.gz"))
    if kind == "p":
        files += sorted(archive.root.glob(f"{folder}/{ticker}.old.p*.json.gz"))
    names = [str(f.relative_to(archive.root))[:-3] for f in files]
    return [item for name in names for item in json.loads(archive.read(name))[key]]


def missing_hours(hours: list[Any]) -> set[int]:
    ends = {c["end_period_ts"] for c in hours}
    return set(range(min(ends), max(ends), 3600)) - ends


def changes_across_gaps(hours: list[Any]) -> int:
    """How often the first quote after a missing hour is not the last quote before it."""

    def quote(candle: dict[str, Any], when: str) -> list[float]:
        return [volume(candle[side], f"{when}_dollars", when) for side in ("yes_bid", "yes_ask")]

    return sum(
        b["end_period_ts"] - a["end_period_ts"] > 3600 and quote(a, "close") != quote(b, "open")
        for a, b in itertools.pairwise(hours)
    )


def check(archive: Archive, day: str, series: str) -> dict[str, Any]:
    markets = kalshi.listing(archive, series, day)
    out: Counter[str] = Counter()
    schemas: Counter[str] = Counter()
    for market in markets:
        ticker = market["ticker"]
        done = market["status"] in ("finalized", "settled", "determined")
        root = "kalshi" if done else f"kalshi/{day}"
        trades = stored(archive, f"{root}/trades", ticker, "p")
        hours = stored(archive, f"{root}/candles", ticker, "60m.")
        minutes = stored(archive, f"{root}/candles", ticker, "1m.")
        out["markets"] += 1
        out["still_open"] += not done
        out["trades"] += len(trades)
        out["trades_from_both_endpoints"] += len(trades) - len({t["trade_id"] for t in trades})
        out["hour_candles"] += len(hours)
        out["minute_candles"] += len(minutes)
        out["without_hour_candles"] += not hours
        trades = list({t["trade_id"]: t for t in trades}.values())
        listed = volume(market, "volume_fp", "volume")
        traded = sum(volume(t, "count_fp", "count") for t in trades)
        out["volume_differs"] += abs(traded - listed) > 0.005 * max(1, listed)
        if hours and minutes:
            quiet = missing_hours(hours)
            out["missing_hours"] += len(quiet)
            busy = {-(-c["end_period_ts"] // 3600) * 3600 for c in minutes}
            out["missing_hours_with_minute_candles"] += len(quiet & busy)
            out["quote_changes_across_a_gap"] += changes_across_gaps(hours)
        for name, candles, step in (("hour", hours, 3600), ("minute", minutes, 60)):
            ends = [c["end_period_ts"] for c in candles]
            out[f"{name}_repeated"] += len(ends) - len(set(ends))
            out[f"{name}_gaps"] += sum(b - a > step for a, b in itertools.pairwise(ends))
            if candles:
                total = sum(volume(c, "volume_fp", "volume") for c in candles)
                out[f"{name}_volume_differs"] += abs(total - listed) > 0.005 * max(1, listed)
        schemas.update(",".join(sorted(c)) for c in hours[:1])
    result: dict[str, Any] = {"events": len({m["event_ticker"] for m in markets}), **out}
    result["candle_schemas"] = dict(schemas)
    return result


def missing_days(archive: Archive, day: str) -> list[str]:
    names = {
        m["event_ticker"].split("-")[1] for m in kalshi.listing(archive, "KXBIGGESTQUAKE", day)
    }
    have = {datetime.strptime(n, "%d%b%y") for n in names if len(n) == 7}
    first, last = min(have), max(have)
    every = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    return [f"{d:%Y-%m-%d}" for d in every if d not in have]


def main(folder: Path, day: str, out: Path) -> None:
    archive = Archive(folder)
    result = {
        "files": len(archive.manifest()),
        "bad_files": len(archive.verify()),
        "missing_days": missing_days(archive, day),
        "series": {series: check(archive, day, series) for series in kalshi.SERIES},
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
