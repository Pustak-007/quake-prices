"""Earthquakes from the USGS Comprehensive Catalog (ComCat), by year, with a count check.

https://earthquake.usgs.gov/fdsnws/event/1/ (public domain). One query returns at most 20,000
events, so the period is cut into windows. The service has a separate ``count`` method; a window
whose rows disagree with it is an error, not a warning.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
from datetime import UTC, datetime, timedelta

from .archive import Archive

API = "https://earthquake.usgs.gov/fdsnws/event/1"


def windows(first_year: int, until: datetime) -> list[tuple[datetime, datetime]]:
    """Half-open quarters [start, end). The last one ends at ``until``."""
    edges = [
        datetime(year, month, 1, tzinfo=UTC)
        for year in range(first_year, until.year + 1)
        for month in (1, 4, 7, 10)
    ]
    edges = [e for e in edges if e < until] + [until]
    return list(itertools.pairwise(edges))


def fetch(archive: Archive, first_year: int, until: datetime, min_mag: float) -> dict[str, int]:
    """Stores one CSV per quarter and returns the totals."""
    rows_total = 0
    for start, end in windows(first_year, until):
        # Both ends are inclusive in this service, at millisecond resolution.
        query = {
            "minmagnitude": f"{min_mag}",
            "starttime": start.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "endtime": (end - timedelta(milliseconds=1)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        }
        name = f"comcat/m{min_mag}/{start:%Y%m%d}-{end:%Y%m%dT%H%M}"
        body = archive.get(
            f"{name}.csv",
            f"{API}/query",
            {**query, "format": "csv", "orderby": "time-asc"},
        )
        count = json.loads(
            archive.get(f"{name}.count.json", f"{API}/count", {**query, "format": "geojson"})
        )["count"]
        rows = sum(1 for _ in csv.DictReader(io.StringIO(body.decode())))
        if rows != count:
            raise RuntimeError(f"{name}: {rows} rows, but the service counts {count}")
        rows_total += rows
    return {"rows": rows_total, "windows": len(windows(first_year, until))}


def fetch_histories(archive: Archive, ids: list[str]) -> dict[str, int]:
    """Every version of each event, with the time at which the USGS published it.

    The catalogue shows only the latest magnitude. The detail of an event also lists the replaced
    versions of its origin, from which ``versions.py`` finds what was known at a moment.
    """
    for event in ids:
        archive.get(
            f"detail/{event}.json",
            f"{API}/query",
            {"eventid": event, "format": "geojson", "includesuperseded": "true"},
        )
    return {"events": len(ids)}


def fetch_deleted(archive: Archive, since: str, until: str, min_mag: float) -> dict[str, int]:
    """Events that the catalogue once showed and then removed, with the time of removal."""
    query = {
        "format": "csv",
        "starttime": since,
        "endtime": until,
        "minmagnitude": f"{min_mag}",
        "includedeleted": "only",
        "orderby": "time-asc",
    }
    rows = list(
        csv.DictReader(io.StringIO(archive.get("deleted.csv", f"{API}/query", query).decode()))
    )
    if any(r["status"] != "deleted" for r in rows):
        raise RuntimeError("the service returned events that are not deleted")
    return {"deleted": len(rows)}
