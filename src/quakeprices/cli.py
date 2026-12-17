"""Command line: fetch the catalogue, its earlier versions and the markets; verify the files."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from .catalog import day, load
from .fetch import comcat, kalshi
from .fetch.archive import Archive


def main() -> None:
    parser = argparse.ArgumentParser(prog="quakeprices", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    quakes = commands.add_parser("fetch-comcat", help="earthquake catalogue of the USGS")
    quakes.add_argument("--first-year", type=int, default=1973)
    quakes.add_argument(
        "--until", default=f"{datetime.now(UTC):%Y-%m-%d}", help="UTC day, excluded"
    )
    quakes.add_argument("--min-mag", type=float, default=4.5)
    markets = commands.add_parser("fetch-kalshi", help="markets, candles and trades")
    markets.add_argument("--day", default=f"{datetime.now(UTC):%Y-%m-%d}", help="folder name")
    versions = commands.add_parser("fetch-versions", help="earlier magnitudes of recent events")
    versions.add_argument("--since", required=True, help="UTC day")
    versions.add_argument("--until", required=True, help="UTC day, excluded")
    versions.add_argument("--out", type=Path, required=True, help="folder for the histories")
    check = commands.add_parser("verify", help="compare the stored files with their checksums")
    for sub in (quakes, markets, versions, check):
        sub.add_argument("folder", type=Path)
    args = parser.parse_args()

    if args.command == "fetch-comcat":
        until = datetime.fromisoformat(args.until).replace(tzinfo=UTC)
        out = comcat.fetch(Archive(args.folder), args.first_year, until, args.min_mag)
    elif args.command == "fetch-kalshi":
        out = kalshi.fetch(Archive(args.folder, per_second=8), args.day)
    elif args.command == "fetch-versions":
        recent = load(args.folder)[0].since(day(args.since))
        recent = recent.before(day(args.until))
        store = Archive(args.out, per_second=2)
        out = comcat.fetch_histories(store, recent.id.tolist())
        out |= comcat.fetch_deleted(store, args.since, args.until, 4.5)
    else:
        bad = Archive(args.folder).verify()
        out = {"files": len(Archive(args.folder).manifest()), "bad": len(bad)}
        print("\n".join(bad))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
