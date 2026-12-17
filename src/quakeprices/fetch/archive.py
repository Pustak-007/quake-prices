"""A folder of raw responses with a log of what was asked, when, and what came back.

Results must be traceable to bytes that a server sent at a known time, because both sources change
after the fact: the USGS revises magnitudes, and the exchange moves old markets to other endpoints.
Nothing is parsed here. A response is written to a temporary name and renamed, so a file that
exists is complete, and an interrupted download continues where it stopped.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import httpx

AGENT = "quake-prices research script"
RETRY = {429, 500, 502, 503, 504}


@dataclass
class Archive:
    """Stores responses as ``<name>.gz`` and describes each one in ``manifest.jsonl``."""

    root: Path
    per_second: float = 4.0
    attempts: int = 6
    client: httpx.Client = field(
        default_factory=lambda: httpx.Client(timeout=120, headers={"User-Agent": AGENT})
    )
    _last: float = 0.0

    def path(self, name: str) -> Path:
        return self.root / f"{name}.gz"

    def read(self, name: str) -> bytes:
        return gzip.decompress(self.path(name).read_bytes())

    def get(self, name: str, url: str, params: dict[str, str] | None = None) -> bytes:
        """The stored response, or a new one if this name was never fetched."""
        if self.path(name).exists():
            return self.read(name)
        body, fetched, status = self._request(url, params or {})
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(gzip.compress(body, mtime=0))
        # The log line goes first: a line without a file is a visible, harmless loose end, while a
        # file without a line would have no known time.
        line = {
            "name": name,
            "url": url,
            "params": params or {},
            "fetched_at": fetched,
            "status": status,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        with (self.root / "manifest.jsonl").open("a") as log:
            log.write(json.dumps(line) + "\n")
        os.replace(part, path)
        return body

    def manifest(self) -> dict[str, dict[str, object]]:
        """The last log line of each name."""
        log = self.root / "manifest.jsonl"
        lines = [json.loads(line) for line in log.read_text().splitlines()]
        return {line["name"]: line for line in lines}

    def verify(self) -> list[str]:
        """Names whose file is missing, unlogged, or differs from the logged checksum."""
        logged = self.manifest()
        files = {str(p.relative_to(self.root))[:-3] for p in self.root.rglob("*.gz")}
        bad = [n for n in files if n not in logged]
        for name, line in logged.items():
            try:
                same = hashlib.sha256(self.read(name)).hexdigest() == line["sha256"]
            except (OSError, EOFError, zlib.error):  # missing, or not a valid gzip file any more
                same = False
            if not same:
                bad.append(name)
        return sorted(bad)

    def _request(self, url: str, params: dict[str, str]) -> tuple[bytes, float, int]:
        problem = ""
        for attempt in range(self.attempts):
            wait = self._last + 1 / self.per_second - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                asked = time.time()
                response = self.client.get(url, params=params)
            except httpx.TransportError as error:
                problem = repr(error)
            else:
                if response.status_code == 200:
                    return response.content, asked, 200
                problem = f"status {response.status_code}: {response.text[:200]}"
                if response.status_code not in RETRY:
                    break
            time.sleep(min(60.0, 2.0**attempt))
        raise RuntimeError(f"{url} {params}: {problem}")
