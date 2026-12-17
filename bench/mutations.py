"""Plants errors in a copy of the code and checks that the tests notice.

python bench/mutations.py results/mutations.json
"""

from __future__ import annotations

import json
import os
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
]  # fmt: skip


def passes(source: Path) -> bool:
    env = {**os.environ, "PYTHONPATH": str(source), "NUMBA_CACHE_DIR": str(source / "cache")}
    command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"]
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True).returncode == 0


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
            noticed = not passes(source)
            if not name and noticed:
                raise SystemExit("the tests fail without any planted error")
            if name:
                rows.append({"file": name, "error": what, "noticed": noticed})
                print("noticed" if noticed else "MISSED ", name, what, flush=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
