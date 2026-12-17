import itertools
import json
from pathlib import Path

import httpx
import pytest

from quakeprices.fetch import kalshi
from quakeprices.fetch.archive import Archive


def archive(root: Path, answers: list[httpx.Response | Exception], attempts: int = 3) -> Archive:
    def handler(request: httpx.Request) -> httpx.Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Archive(root, per_second=1e9, attempts=attempts, client=client)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)


def test_second_request_is_served_from_disk(tmp_path: Path) -> None:
    store = archive(tmp_path, [httpx.Response(200, content=b"first")])
    assert store.get("a/b.json", "https://x.test/") == b"first"
    assert store.get("a/b.json", "https://x.test/") == b"first"  # no answer left: would fail
    assert store.verify() == []


def test_retries_busy_server_and_lost_connection(tmp_path: Path) -> None:
    answers = [httpx.Response(429), httpx.ConnectError("x"), httpx.Response(200, content=b"ok")]
    assert archive(tmp_path, answers).get("n", "https://x.test/") == b"ok"


def test_error_leaves_nothing_behind(tmp_path: Path) -> None:
    store = archive(tmp_path, [httpx.Response(404, content=b"no")])
    with pytest.raises(RuntimeError, match="404"):
        store.get("n", "https://x.test/")
    assert list(tmp_path.rglob("*.gz")) == []


def test_verify_notices_changed_missing_and_unlogged_files(tmp_path: Path) -> None:
    store = archive(tmp_path, [httpx.Response(200, content=b"1") for _ in range(3)])
    for name in ("changed", "missing", "fine"):
        store.get(name, "https://x.test/")
    store.path("changed").write_bytes(store.path("changed").read_bytes()[:-4] + b"\2\0\0\0")
    store.path("missing").unlink()
    store.path("fine").rename(store.path("unlogged"))
    with pytest.raises(Exception):  # noqa: B017  the gzip checksum notices the change by itself
        store.read("changed")
    assert set(store.verify()) == {"changed", "missing", "fine", "unlogged"}


def test_pages_follow_the_cursor(tmp_path: Path) -> None:
    def page(items: list[int], cursor: str) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"k": items, "cursor": cursor}))

    store = archive(tmp_path, [page([1, 2], "next"), page([3], "")])
    assert kalshi.pages(store, "list", "https://x.test/", {}, "k") == [1, 2, 3]
    assert store.manifest()["list.p1.json"]["params"] == {"cursor": "next"}


def test_spans_cover_the_life_of_a_market_once() -> None:
    spans = list(kalshi.spans(0, 700_000, 1))
    assert spans[0][0] == 0 and spans[-1][1] == 700_000
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    assert max(b - a for a, b in spans) <= 5000 * 60


def test_older_trades_of_a_market_across_the_cutoff_come_from_the_other_endpoint(
    tmp_path: Path,
) -> None:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path.split("v2")[1])
        if asked[-1] == "/historical/cutoff":
            return httpx.Response(200, json={"trades_created_ts": "2026-10-18T00:00:00Z"})
        return httpx.Response(200, json={"trades": [], "cursor": ""})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = Archive(tmp_path, per_second=1e9, client=client)
    market = {"ticker": "A", "status": "finalized", "_source": "live"}
    kalshi.trades(store, {**market, "open_time": "2026-10-19T00:00:00Z"}, "d")
    assert "/historical/trades" not in asked
    kalshi.trades(store, {**market, "ticker": "B", "open_time": "2026-10-17T20:00:00Z"}, "d")
    assert asked[-1] == "/historical/trades"
