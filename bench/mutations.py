"""Plants errors in a copy of the code and checks that the tests notice.

python bench/mutations.py results/mutations.json

The number of tests that pass without any planted error goes to results/tests.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ERRORS = [
    ("etas.py", "if end > first:", "if end > first + 1:", "first scored event has no rate"),
    ("etas.py", "time[end] == time[i]", "end == i", "simultaneous events excite each other"),
    ("etas.py", "dw_c = -w * rates", "dw_c = w * rates", "sign of the slope in c"),
    ("etas.py", "np.log(rates) - digamma(p)", "np.log(rates)", "slope in p without digamma"),
    ("etas.py", "STEP = 0.4", "STEP = 1.2", "too few decay rates"),
    ("etas.py", "SLOWEST = 1e-16", "SLOWEST = 1e-6", "slow decay rates missing"),
    ("etas.py", "np.maximum(data.start - data.time, 0)", "np.zeros(len(data.time))", "aftershocks before the window counted"),
    ("etas.py", "if counts and stop > start:", "if True:", "expected count includes the past"),
    ("etas.py", "1 / 2 + x / 3", "1 / 2 + x / 2", "series of the slope near p = 1"),
    ("fit.py", "gradient * scale(params)", "gradient", "chain rule forgotten"),
    ("fit.py", "0.5 + level / 2", "level", "one-sided interval"),
    ("magnitudes.py", "np.asarray(strike) - WIDTH / 2", "np.asarray(strike)", "strike without rounding"),
    ("magnitudes.py", "q = mean / (1 + mean)", "q = np.exp(-1 / mean)", "b as if not binned"),
    ("magnitudes.py", "np.searchsorted(-survival, -u, side=\"right\")", "np.searchsorted(-survival, -u, side=\"right\") + 1", "sampled magnitudes one bin up"),
    ("catalog.py", "self.time < end", "self.time <= end", "cut includes its end"),
    ("catalog.py", "np.floor(np.asarray(mag) * 10 + 0.5)", "np.rint(np.asarray(mag) * 10)", "halves round to even"),
    ("catalog.py", "if row[\"type\"] != \"earthquake\":", "if False:", "explosions counted"),
    ("completeness.py", "share: float = 0.95", "share: float = 0.5", "goodness of fit too lax"),
    ("completeness.py", "if np.any(near & (since < 0)", "if False and np.any(near & (since < 0)", "aftershock taken as a main shock"),
    ("simulate.py", "low[parent] + (high - low)[parent] * rng", "high[parent] * rng", "aftershocks of history at wrong times"),
    ("simulate.py", "(parents_m / 10 - law.low)", "(parents_m / 10 - law.low + 0.05)", "boost from the wrong magnitude"),
    ("residuals.py", "kstest(compensated / total", "kstest(compensated / compensated[-1]", "path scaled to its last event"),
    ("fetch/comcat.py", "if rows != count:", "if False:", "count check off"),
    ("fetch/kalshi.py", "if not cursor:", "if True:", "only the first page"),
    ("fetch/kalshi.py", "if not old and", "if False and", "older trades not asked for"),
    ("fetch/archive.py", "if not same:", "if False:", "checksum ignored"),
    ("forecast.py", "time[e] < moments[d]", "time[e] <= moments[d]", "event at the moment of the forecast used"),
    ("forecast.py", "known += w[j] * reach[r, j]", "known += 0 * reach[r, j]", "aftershocks of new events forgotten"),
    ("forecast.py", "-q.mu * days * self.background", "-q.mu * self.background", "background of one day only"),
    ("forecast.py", "tail = law.survival(np.asarray(strikes) / 10 - WIDTH / 2)", "tail = law.survival(np.asarray(strikes) / 10)", "Poisson strike without rounding"),
    ("forecast.py", "bins(law)[0] < np.asarray(strikes)", "bins(law)[0] <= np.asarray(strikes)", "strike itself counted as below"),
    ("forecast.py", "0.5 - x / 6 + x**2 / 24", "0.5 - x / 3 + x**2 / 24", "series for slow decay rates"),
    ("forecast.py", "fade, old, new, kernel", "fade, new, old, kernel", "ends of a step swapped"),
    ("daily.py", "past = time < cut", "past = time <= cut", "fit sees an event at its end"),
    ("daily.py", "tenth[time >= LAW_START]", "tenth", "magnitude law from all years"),
    ("daily.py", "np.searchsorted(time, moments) - np", "np.searchsorted(time, moments + 1) - np", "recent rate sees the day itself"),
    ("daily.py", "largest[:, None] < STRIKES", "largest[:, None] <= STRIKES", "past days at the strike count as below"),
    ("score.py", "strikes, largest, side=\"right\"", "strikes, largest, side=\"left\"", "magnitude at the strike does not reach it"),
    ("score.py", "time < first + days", "time <= first + days + 1", "day after the period counted"),
    ("score.py", "rng.random(n) < 1 / block", "rng.random(n) < 2 / block", "blocks half as long"),
    ("score.py", "+ np.arange(n) - starts[place]", "+ 0 * starts[place]", "blocks repeat one day"),
    ("score.py", "level: float = 0.95", "level: float = 0.5", "interval narrower than it says"),
    ("score.py", "[0.5 - level / 2, 0.5 + level / 2]", "[0.5 - level / 2, 0.95]", "upper limit too low"),
    ("daily.py", "days: float = 365.0", "days: float = 730.0", "recent rate over two years"),
    ("daily.py", 'day("2005-01-01")', 'day("2000-01-01")', "another start year for the magnitude law"),
    ("magnitudes.py", "join: float = 6.5", "join: float = 8.0", "empirical law joined elsewhere"),
    ("residuals.py", "scores[:-1], scores[1:]", "scores[:-2], scores[2:]", "correlation of the next but one"),
    ("versions.py", "near_in_time & near", "near_in_time | near", "a twin needs only the time or the place"),
    ("versions.py", "if getattr(v, clock) <= moment:", "if True:", "versions from the future used"),
    ("versions.py", "v.sent >= old.sent", "True", "late arrival replaces a newer version"),
    ("versions.py", "key=lambda v: (v.weight, v.sent)", "key=lambda v: (v.sent, v.weight)", "newest source shown, not the heaviest"),
    ("versions.py", "if not v.deleted]", "]", "deleted products still shown"),
    ("versions.py", "d.time <= moment < d.removed", "d.time <= moment", "deleted events shown for ever"),
    ("versions.py", "& (time < moment)", "", "event dated after the moment used"),
    ("versions.py", "tenths(mag)\n    keep", "np.floor(mag * 10).astype(np.int64)\n    keep", "early magnitudes cut, not rounded"),
    ("fetch/comcat.py", '"includedeleted": "only",', "", "deleted events not asked for"),
    ("layers.py", "shifted = norm.ppf(chance) + self.price", "shifted = norm.ppf(chance) - self.price", "load with the wrong sign"),
    ("layers.py", "t.cdf(shifted, self.freedom)", "norm.cdf(shifted)", "Student law replaced by the normal one"),
    ("layers.py", "1 - np.cumprod(1 - load.apply(each), axis=0)", "load.apply(chance)", "load on the whole term"),
    ("layers.py", "np.append(0.0, lost[:-1])", "lost", "spread paid on what is left after the loss"),
    ("layers.py", "YEAR * n, factors", "YEAR, factors", "every term one year long"),
    ("market.py", "-(-7 * contracts", "-(-8 * contracts", "fee rate 0.08"),
    ("market.py", "return -(-7 * contracts * price * (UNIT - price) // 10**8)", "return 7 * contracts * price * (UNIT - price) // 10**8", "fee rounded down"),
    ("market.py", 'int(part.ljust(4, "0"))', "int(part)", "prices with two decimals misread"),
    ("market.py", "LOWEST_BID = CENT", "LOWEST_BID = 0", "a strike without a bid counts"),
    ("market.py", "HIGHEST_ASK = UNIT - CENT", "HIGHEST_ASK = UNIT", "a strike without an ask counts"),
    ("market.py", 'np.searchsorted(h.end, moment, side="right")', 'np.searchsorted(h.end, moment, side="left")', "candle that ends at the moment not used"),
    ("market.py", "if market.closed <= moment:", "if market.closed < moment:", "market closed at the moment still counts"),
    ("market.py", "if market.opened >= moment:", "if market.opened > moment:", "market opening at the moment counts"),
    ("market.py", "if bid >= ask:", "if bid > ask:", "locked quote counts"),
    ("market.py", "np.log1p(-chance)", "np.log(chance)", "No scored with the chance of Yes"),
    ("market.py", "if chance * UNIT > quote.ask + fee * CENT + extra:", "if chance * UNIT > quote.ask + extra:", "fee of a Yes ignored"),
    ("market.py", "price = UNIT - quote.bid", "price = UNIT - quote.ask", "No bought at one minus the ask"),
    ("market.py", "float(won) - self.price / UNIT - self.fee / 100", "float(won) - self.price / UNIT", "fee not paid"),
    ("market.py", 'units(market.value) != UNIT * (market.result == "yes")', "False", "settlement value not checked"),
    ("market.py", "if by_name != by_field:", "if False:", "strike of the ticker not checked"),
    ("market.py", "if seen[when] != quote:", "if False:", "two different candles for one hour kept"),
    ("market.py", "extra = round(margin * UNIT)", "extra = 0", "margin ignored"),
    ("intraday.py", "cut = moment - delay", "cut = moment", "events of the last hour used"),
    ("intraday.py", "start = max(cut, start_of_day)", "start = start_of_day", "window starts at midnight at every moment"),
    ("intraday.py", "tenth[time >= start_of_day]", "tenth[time >= start_of_day - 1]", "yesterday's events decide today's strikes"),
    ("intraday.py", "reached = largest >= STRIKES", "reached = largest > STRIKES", "event at the strike does not reach it"),
    ("intraday.py", "self.window(start_of_day + 1 - start)", "self.window(1.0)", "window always a whole day"),
    ("intraday.py", "key = round(length * 86400)", "key = round(length)", "windows of other lengths share a solution"),
    ("intraday.py", "ratio = means[:, 0] / means[:, 1]", "ratio = means[:, 0]", "resampled sum not divided by its count"),
    ("intraday.py", "np.where(counted, values, 0.0)", "values", "values of days without a count used"),
]  # fmt: skip


TIMEOUT = 900  # seconds; a planted error that only makes the tests hang is reported apart


def passing(source: Path) -> int | None:
    """How many tests pass; 0 if any fails, None if they did not end in time."""
    env = {**os.environ, "PYTHONPATH": str(source), "NUMBA_CACHE_DIR": str(source / "cache")}
    command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"]
    try:
        run = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return None
    found = re.search(r"(\d+) passed", run.stdout)
    return int(found[1]) if run.returncode == 0 and found else 0


def main(out: Path) -> None:
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for number, (name, old, new, what) in enumerate([("", "", "", "no error"), *ERRORS]):
            source = Path(folder) / str(number)
            shutil.copytree(ROOT / "src", source, ignore=shutil.ignore_patterns("__pycache__"))
            if name:
                path = source / "quakeprices" / name
                text = path.read_text()
                if text.count(old) != 1:
                    raise SystemExit(f"{name}: {old!r} occurs {text.count(old)} times")
                path.write_text(text.replace(old, new))
            tests = passing(source)
            if not name:
                if not tests:
                    raise SystemExit("the tests fail without any planted error")
                out.with_name("tests.json").write_text(json.dumps({"tests": tests}) + "\n")
            else:
                by = "timeout" if tests is None else "failure" if tests == 0 else "missed"
                rows.append({"file": name, "error": what, "noticed": by != "missed", "by": by})
                print(by, name, what, flush=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
