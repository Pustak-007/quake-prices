"""What the USGS catalogue showed at a past moment, from the stored versions of each event.

The catalogue file holds only the latest magnitude. The detail of an event also lists every replaced
origin, each with the time at which the catalogue got it. Several networks can describe one event.
Each network's product has a code, a new version replaces the older one of the same source and code,
and the catalogue shows the product with the largest ``preferredWeight``.

So the state at a moment is: products indexed by then, the last one of each source and code, without
deleted ones, and of those the one with the largest weight. Applied to all versions this must give
today's catalogue, which ``bench/revisions.py`` checks for every event.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog, day, distance_km, tenths
from .fetch.archive import Archive

MS = 86400e3  # milliseconds in a day


@dataclass(frozen=True)
class Version:
    indexed: float  # days since 1970; when the catalogue got it
    sent: float  # when its author made it
    source: str
    code: str
    weight: float
    deleted: bool
    time: float  # origin time
    mag: float


@dataclass(frozen=True)
class Event:
    id: str
    versions: tuple[Version, ...]  # by time of indexing


def parse(event: str, detail: dict[str, Any]) -> Event:
    found = []
    for product in detail["properties"]["products"]["origin"]:
        p = product["properties"]
        deleted = product["status"].upper() == "DELETE"
        if not deleted and ("magnitude" not in p or "eventtime" not in p):
            raise ValueError(f"{event}: an origin without a magnitude or a time")
        found.append(
            Version(
                indexed=product["indexTime"] / MS,
                sent=product["updateTime"] / MS,
                source=product["source"],
                code=product["code"],
                weight=float(product["preferredWeight"]),
                deleted=deleted,
                time=np.nan if deleted else day(p["eventtime"]),
                mag=np.nan if deleted else float(p["magnitude"]),
            )
        )
    return Event(event, tuple(sorted(found, key=lambda v: (v.indexed, v.sent))))


def public(event: Event, moment: float, clock: str = "indexed") -> Version | None:
    """The version that the catalogue showed at ``moment``, or None if it showed nothing.

    ``clock`` is "indexed", or "sent" to see how much the difference between the two matters.
    """
    latest: dict[tuple[str, str], Version] = {}
    for v in event.versions:
        if getattr(v, clock) <= moment:
            old = latest.get((v.source, v.code))
            # A version that was sent earlier but arrived later does not replace a newer one.
            if old is None or v.sent >= old.sent:
                latest[v.source, v.code] = v
    live = [v for v in latest.values() if not v.deleted]
    return max(live, key=lambda v: (v.weight, v.sent), default=None)


def first_public(event: Event) -> Version:
    """What was shown when the event first appeared."""
    for v in event.versions:
        shown = public(event, v.indexed)
        if shown is not None:
            return shown
    raise ValueError(f"{event.id} was never shown")


@dataclass(frozen=True)
class Deleted:
    """An event that the catalogue removed. Its magnitude is the last one it showed."""

    id: str
    time: float
    mag: float
    lat: float
    lon: float
    removed: float


def load_events(folder: Path) -> list[Event]:
    archive = Archive(folder)
    names = sorted(p.name[:-3] for p in (folder / "detail").glob("*.json.gz"))
    if not names:
        raise FileNotFoundError(f"no versions under {folder}; run quakeprices fetch-versions")
    return [parse(n[:-5], json.loads(archive.read(f"detail/{n}"))) for n in names]


def load_deleted(folder: Path) -> list[Deleted]:
    rows = csv.DictReader(io.StringIO(Archive(folder).read("deleted.csv").decode()))
    return [
        Deleted(
            r["id"], day(r["time"]), float(r["mag"]), float(r["latitude"]), float(r["longitude"]),
            day(r["updated"]),
        )
        for r in rows
    ]  # fmt: skip


def has_twin(event: Deleted, catalog: Catalog) -> bool:
    """Is a deleted event a second copy of one that stayed: within 100 s and 1,000 km?"""
    near_in_time = np.abs(catalog.time - event.time) * 86400 < 100
    near = distance_km(catalog.lat, catalog.lon, event.lat, event.lon) < 1000
    return bool(np.any(near_in_time & near))


def known(
    events: list[Event], deleted: list[Deleted], moment: float, low: float
) -> tuple[np.ndarray, np.ndarray]:
    """Origin times and magnitudes (tenths) of at least ``low`` shown at ``moment``, ascending.

    Deleted events are shown from their origin time until their removal. When they were first shown
    is not stored, so this is the longest they can have been there.
    """
    shown = [(v.time, v.mag) for e in events if (v := public(e, moment)) is not None]
    shown += [(d.time, d.mag) for d in deleted if d.time <= moment < d.removed]
    if not shown:
        return np.empty(0), np.empty(0, np.int64)
    time, mag = np.array(sorted(shown)).T
    size = tenths(mag)
    keep = (size >= round(low * 10)) & (time < moment)
    return time[keep], size[keep]
