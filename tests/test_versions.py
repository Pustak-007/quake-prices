"""What was public at a moment, on small histories written by hand."""

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from revisions import code_age

from quakeprices.catalog import Catalog
from quakeprices.fetch import comcat
from quakeprices.fetch.archive import Archive
from quakeprices.versions import (
    MS,
    Deleted,
    Event,
    first_public,
    has_twin,
    known,
    load_deleted,
    load_events,
    parse,
    public,
)

T0 = 20_000.0  # days since 1970, the moment of the earthquake
HOUR = 1 / 24


def product(
    after: float, mag: float | None, source: str = "us", weight: int = 158,
    status: str = "UPDATE", arrives: float = 0.0, origin: str = "2024-10-04T00:00:00.000Z",
) -> dict[str, Any]:  # fmt: skip
    """One origin, sent ``after`` hours after the earthquake and indexed ``arrives`` hours later."""
    sent = (T0 + after * HOUR) * MS
    properties = {} if mag is None else {"magnitude": str(mag), "eventtime": origin}
    return {
        "indexTime": sent + arrives * HOUR * MS, "updateTime": sent, "source": source,
        "code": source + "1", "preferredWeight": weight, "status": status,
        "properties": properties,
    }  # fmt: skip


def event(*products: dict[str, Any], name: str = "e") -> Event:
    return parse(name, {"properties": {"products": {"origin": list(products)}}})


def shown(e: Event, after: float, clock: str = "indexed") -> float | None:
    v = public(e, T0 + after * HOUR, clock)
    return None if v is None else v.mag


def test_the_latest_version_is_shown_from_its_moment_on() -> None:
    e = event(product(5, 5.4), product(1, 5.1))  # files list the newest first
    assert [shown(e, h) for h in (0.5, 1, 4.9, 5, 100)] == [None, 5.1, 5.1, 5.4, 5.4]
    assert first_public(e).mag == 5.1


def test_the_heavier_source_wins_whatever_its_age() -> None:
    e = event(product(1, 4.9, "ak", 7), product(2, 5.2, "us", 158), product(9, 4.8, "ak", 7))
    assert [shown(e, h) for h in (1.5, 3, 10)] == [4.9, 5.2, 5.2]


def test_a_deleted_product_gives_way_to_the_other_source() -> None:
    e = event(
        product(1, 4.9, "ak", 7), product(2, 5.2), product(3, None, status="DELETE")
    )  # fmt: skip
    assert [shown(e, h) for h in (2.5, 3)] == [5.2, 4.9]
    gone = event(product(1, 5.0), product(2, None, status="DELETE"))
    assert shown(gone, 3) is None
    assert first_public(gone).mag == 5.0


def test_a_late_arrival_does_not_replace_a_newer_version() -> None:
    e = event(product(1, 5.0, arrives=4), product(2, 5.3))
    assert [shown(e, h) for h in (1.5, 3, 6)] == [None, 5.3, 5.3]
    assert shown(e, 1.5, "sent") == 5.0


def test_a_product_without_magnitude_is_an_error() -> None:
    with pytest.raises(ValueError, match="without a magnitude"):
        event(product(1, None))


def test_known_rounds_filters_and_sorts() -> None:
    later = event(product(1, 4.95, origin="2024-10-04T00:30:00Z"), name="a")  # shows as 5.0
    small = event(product(1, 4.94), name="b")
    earlier = event(product(1, 6.2), name="c")
    ghost = Deleted("d", T0 + HOUR, 7.0, 0, 0, T0 + 5 * HOUR)
    events = [later, small, earlier]
    time, size = known(events, [ghost], T0 + 4 * HOUR, 5.0)
    assert size.tolist() == [62, 50, 70]
    assert np.all(np.diff(time) > 0)
    assert known(events, [ghost], T0 + 5 * HOUR, 5.0)[1].tolist() == [62, 50]  # removed at 5
    assert known(events, [ghost], T0 + 0.9 * HOUR, 5.0)[1].tolist() == []


def test_known_drops_an_event_dated_after_the_moment() -> None:
    e = event(product(1, 5.5, origin="2024-10-04T03:00:00Z"))
    assert len(known([e], [], T0 + 2 * HOUR, 5.0)[0]) == 0


def test_files_are_read_and_deleted_events_are_asked_for(tmp_path: Path) -> None:
    detail = {"properties": {"products": {"origin": [product(1, 5.1)]}}}
    table = (
        "time,latitude,longitude,mag,id,updated,status\n"
        "2024-10-04T00:00:00.000Z,1,2,5.3,x1,2024-10-04T06:00:00.000Z,{}\n"
    )
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(dict(request.url.params))
        if "eventid" in request.url.params:
            return httpx.Response(200, content=json.dumps(detail).encode())
        return httpx.Response(200, content=table.format("deleted").encode())

    store = Archive(tmp_path, 1e9, client=httpx.Client(transport=httpx.MockTransport(handler)))
    comcat.fetch_histories(store, ["e1"])
    assert comcat.fetch_deleted(store, "2024-10-01", "2024-10-05", 4.5) == {"deleted": 1}
    assert asked[0]["includesuperseded"] == "true"
    assert asked[1]["includedeleted"] == "only"
    assert [e.id for e in load_events(tmp_path)] == ["e1"]
    assert load_deleted(tmp_path) == [Deleted("x1", 20_000.0, 5.3, 1.0, 2.0, 20_000.25)]


def test_twins_are_near_in_time_and_in_space() -> None:
    n = 2
    stays = Catalog(
        time=np.array([100.0, 200.0]), mag=np.full(n, 5.0), lat=np.array([0.0, 50.0]),
        lon=np.array([179.9, 10.0]), updated=np.zeros(n), mag_type=np.full(n, "mb"),
        reviewed=np.full(n, True), id=np.array(["a", "b"]),
    )  # fmt: skip
    second = 1 / 86400

    def gone(time: float, lat: float, lon: float) -> Deleted:
        return Deleted("x", time, 5.0, lat, lon, 300.0)

    assert has_twin(gone(100 + 99 * second, 0, -179.9), stays)  # 22 km away, across the date line
    assert not has_twin(gone(100 + 101 * second, 0, 179.9), stays)
    assert not has_twin(gone(100, 0, 170), stays)  # 1,100 km
    assert not has_twin(gone(200, 0, 179.9), stays)  # the place of one and the time of the other


def test_codes_tell_late_events_from_lost_versions() -> None:
    """Ten prompt events, one a day, with codes in order, and one event of day 0 shown on day 8."""

    def code(number: int) -> str:
        digits = "0123456789abcdefghijklmnopqrstuvwxyz"
        return "us6000" + digits[number // 36] + digits[number % 36]

    prompt = [Event(code(40 + 2 * i), ()) for i in range(10)]
    time = np.arange(11, dtype=float)
    time[10] = 0.0
    wait = np.array([20.0] * 10 + [8 * 1440.0])
    created_late = [*prompt, Event(code(40 + 2 * 7 - 1), ())]  # its code belongs to day 7
    found = code_age(created_late, time, wait)
    assert found["code_issued_days_after_origin_median"] == 7
    assert found["share_of_codes_issued_over_a_day_after"] == 1
    lost = [*prompt, Event(code(39), ())]  # its code belongs to day 0
    assert code_age(lost, time, wait)["share_of_codes_issued_over_a_day_after"] == 0
