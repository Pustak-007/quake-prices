"""The earthquake catalogue as arrays, with nothing later than a stated moment.

``Catalog.before`` is the only way other code should cut a catalogue in time, so that a fit on a
training period cannot see events after it by accident. It removes events by origin time. It cannot
remove what the USGS learned later about the events that stay: magnitudes are today's values. Use
``updated`` to measure how much that matters.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .fetch.archive import Archive

DAY = 86400.0


def day(text: str) -> float:
    """Days since 1970-01-01 UTC of an ISO date or time."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp() / DAY


@dataclass(frozen=True)
class Catalog:
    time: np.ndarray  # days since 1970-01-01 UTC, ascending
    mag: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    updated: np.ndarray  # days; last change of the catalogue entry
    mag_type: np.ndarray
    reviewed: np.ndarray
    id: np.ndarray

    def __len__(self) -> int:
        return len(self.time)

    def keep(self, mask: np.ndarray) -> Catalog:
        return Catalog(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    def before(self, end: float) -> Catalog:
        return self.keep(self.time < end)

    def since(self, start: float) -> Catalog:
        return self.keep(self.time >= start)

    def at_least(self, mag: float) -> Catalog:
        """Events whose magnitude rounds to ``mag`` or more (bins of 0.1)."""
        return self.keep(tenths(self.mag) >= round(mag * 10))


def tenths(mag: np.ndarray) -> np.ndarray:
    """Magnitude in whole tenths, halves rounded up, as a page with one decimal shows it.

    5.85 is stored as a little less than 5.85, but the product with 10 is rounded to 58.5 exactly.
    That holds for every magnitude with two decimals from 0 to 11, which the tests check.
    """
    return np.floor(np.asarray(mag) * 10 + 0.5).astype(np.int64)


def load(folder: Path, min_mag: float = 4.5) -> tuple[Catalog, dict[str, int]]:
    """All stored quarters as one catalogue, and counts of what was left out."""
    archive = Archive(folder)
    names = sorted(
        str(p.relative_to(folder))[:-3] for p in folder.glob(f"comcat/m{min_mag}/*.csv.gz")
    )
    if not names:
        raise FileNotFoundError(f"no catalogue under {folder}; run quakeprices fetch-comcat")
    ends = [n.split("/")[-1].split("-")[1][:8] for n in names]
    starts = [n.split("/")[-1].split("-")[0] for n in names]
    if starts[1:] != ends[:-1]:
        raise ValueError("the stored quarters do not join up")
    rows: dict[str, dict[str, str]] = {}
    counts = {"rows": 0, "repeated_id": 0, "not_earthquake": 0, "below_asked": 0}
    for name in names:
        for row in csv.DictReader(io.StringIO(archive.read(name).decode())):
            counts["rows"] += 1
            if row["type"] != "earthquake":
                counts["not_earthquake"] += 1
            elif row["id"] in rows:
                counts["repeated_id"] += 1
            elif float(row["mag"]) < min_mag:  # the service returns such rows now and then
                counts["below_asked"] += 1
            else:
                rows[row["id"]] = row
    kept = sorted(rows.values(), key=lambda r: r["time"])
    counts["kept"] = len(kept)
    return (
        Catalog(
            time=np.array([day(r["time"]) for r in kept]),
            mag=np.array([float(r["mag"]) for r in kept]),
            lat=np.array([float(r["latitude"]) for r in kept]),
            lon=np.array([float(r["longitude"]) for r in kept]),
            updated=np.array([day(r["updated"]) for r in kept]),
            mag_type=np.array([r["magType"].lower() for r in kept]),
            reviewed=np.array([r["status"] == "reviewed" for r in kept]),
            id=np.array([r["id"] for r in kept]),
        ),
        counts,
    )


def distance_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Great-circle distance on a sphere of radius 6371 km."""
    a, b = np.radians(lat), np.radians(lat0)
    half = np.sin((a - b) / 2) ** 2
    half = half + np.cos(a) * np.cos(b) * np.sin(np.radians(lon - lon0) / 2) ** 2
    result: np.ndarray = 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(half, 1)))
    return result
