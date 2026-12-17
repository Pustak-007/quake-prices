import itertools
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest

from quakeprices.catalog import day, distance_km, load
from quakeprices.fetch import comcat
from quakeprices.fetch.archive import Archive

HEADER = "time,latitude,longitude,mag,magType,id,updated,type,status\n"
JAN = "1973-01-05T00:00:00.000Z,1,2,5.2,mb,a,2014-01-01T00:00:00.000Z,earthquake,reviewed\n"
BOMB = "1973-01-06T00:00:00.000Z,1,2,5.9,mb,b,2014-01-01T00:00:00.000Z,nuclear explosion,reviewed\n"
LOW = "1973-02-06T00:00:00.000Z,1,2,3.38,ml,d,2014-01-01T00:00:00.000Z,earthquake,reviewed\n"
MAY = "1973-05-01T12:00:00.000Z,1,2,6.12,MW,c,2014-01-01T00:00:00.000Z,earthquake,automatic\n"


def service(root: Path, miscount: int = 0) -> Archive:
    """A model of the USGS service that knows four events and honours both ends of the window."""

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        inside = [
            row
            for row in (JAN, BOMB, LOW, MAY)
            if q["starttime"] <= row.split("Z")[0] <= q["endtime"]
        ]
        if request.url.path.endswith("count"):
            return httpx.Response(200, json={"count": len(inside) + miscount})
        return httpx.Response(200, content=HEADER + "".join(inside))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Archive(root, per_second=1e9, client=client)


def test_fetch_and_load(tmp_path: Path) -> None:
    totals = comcat.fetch(service(tmp_path), 1973, datetime(1973, 6, 1, tzinfo=UTC), 4.5)
    assert totals == {"rows": 4, "windows": 2}
    catalog, counts = load(tmp_path)
    assert counts == {"rows": 4, "repeated_id": 0, "not_earthquake": 1, "below_asked": 1, "kept": 2}
    assert catalog.id.tolist() == ["a", "c"]
    assert catalog.mag_type.tolist() == ["mb", "mw"]
    assert catalog.reviewed.tolist() == [True, False]
    assert catalog.time[1] - catalog.time[0] == pytest.approx(116.5)
    assert catalog.before(day("1973-05-01T12:00:00")).id.tolist() == ["a"]  # the end is left out
    assert catalog.since(day("1973-05-01T12:00:00")).id.tolist() == ["c"]
    assert catalog.at_least(6.1).id.tolist() == ["c"]
    assert catalog.at_least(6.2).id.tolist() == []


def test_a_wrong_count_stops_the_download(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="counts"):
        comcat.fetch(service(tmp_path, miscount=1), 1973, datetime(1973, 6, 1, tzinfo=UTC), 4.5)


def test_a_missing_quarter_is_noticed(tmp_path: Path) -> None:
    comcat.fetch(service(tmp_path), 1973, datetime(1973, 12, 1, tzinfo=UTC), 4.5)
    next(tmp_path.glob("comcat/m4.5/19730401*.csv.gz")).unlink()
    with pytest.raises(ValueError, match="join"):
        load(tmp_path)


def test_windows_touch_and_stop_at_the_end() -> None:
    cut = comcat.windows(2025, datetime(2026, 2, 3, tzinfo=UTC))
    assert len(cut) == 5
    assert all(a[1] == b[0] for a, b in itertools.pairwise(cut))
    assert cut[-1][1] == datetime(2026, 2, 3, tzinfo=UTC)


def test_distance() -> None:
    quarter = distance_km(np.array([0.0, 90.0]), np.array([90.0, 0.0]), 0.0, 0.0)
    assert quarter == pytest.approx(6371 * np.pi / 2)
