"""Does the fit find the truth? Simulated catalogues with known parameters.

    python bench/recovery.py results/recovery.json [--catalogues 300]

Three questions:

1. ``stationary``: bias of the estimates and coverage of the 95% intervals, at two sizes.
2. ``drift``: the background changes in steps of some years, as a change in detection would make
   it, while the fitted model has a constant one. Where do the estimates go?
3. ``blind``: small events are missing for a while after large ones.

The parameters are round numbers near those of global catalogues, chosen before the runs.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from quakeprices.etas import NAMES, Data, Params
from quakeprices.fit import fit, to_free
from quakeprices.magnitudes import Tapered
from quakeprices.simulate import branching_ratio, simulate

LAW = Tapered(1.0, 8.8, 5.0)
TRUTH = Params(mu=2.5, k=0.02, alpha=1.5, c=0.02, p=1.2)
BURN_IN = 3650.0
STEPS = (0.75, 1.0, 1.25, 1.0)  # factors on the background, each for a quarter of the window

# After a shock M the catalogue is complete above M - BLIND - 0.75 log10(days). Helmstetter, Kagan
# and Jackson (2006) give 4.5 for the dense network of southern California. One unit less is
# assumed for the globe, which is about what results/catalog.json shows under "after_large".
BLIND = 3.5


def one(job: tuple[str, float, int]) -> dict[str, object]:
    kind, length, seed = job
    rng = np.random.default_rng([seed, int(length), len(kind)])
    end = BURN_IN + length
    if kind == "drift":
        time, mag = simulate(TRUTH, LAW, 0, BURN_IN, rng)
        for i, factor in enumerate(STEPS):
            part = Params(TRUTH.mu * factor, *TRUTH.array()[1:])
            start, stop = (BURN_IN + length * j / len(STEPS) for j in (i, i + 1))
            t, m = simulate(part, LAW, start, stop, rng, (time, mag))
            time, mag = np.append(time, t), np.append(mag, m)
    else:
        time, mag = simulate(TRUTH, LAW, 0, end, rng)
    if kind == "blind":
        keep = np.ones(len(time), bool)
        for i in np.flatnonzero(mag >= 70):
            since = time - time[i]
            after = (since > 0) & (since < 1)
            lost = mag[after] / 10 < mag[i] / 10 - BLIND - 0.75 * np.log10(since[after])
            keep[np.flatnonzero(after)[lost]] = False
        time, mag = time[keep], mag[keep]
    found = fit(Data(time, mag / 10 - LAW.low, BURN_IN, end))
    low, high = found.interval()
    z = (to_free(found.params) - to_free(TRUTH)) / np.sqrt(np.diag(found.covariance))
    return {
        "events": found.events,
        "estimate": found.params.array().tolist(),
        "covered": ((low.array() <= TRUTH.array()) & (TRUTH.array() <= high.array())).tolist(),
        "z": z.tolist(),
        "has_errors": bool(np.all(np.isfinite(found.covariance))),
    }


def summary(rows: list[dict[str, object]]) -> dict[str, object]:
    estimates = np.array([r["estimate"] for r in rows])
    covered = np.array([r["covered"] for r in rows])
    z = np.array([r["z"] for r in rows])
    usable = np.array([r["has_errors"] for r in rows])
    n = len(rows)
    out: dict[str, object] = {
        "catalogues": n,
        "mean_events": float(np.mean([r["events"] for r in rows])),
        "without_errors": int(np.sum(~usable)),
    }
    for i, name in enumerate(NAMES):
        share = float(covered[:, i].mean())
        out[name] = {
            "truth": float(TRUTH.array()[i]),
            "mean": float(estimates[:, i].mean()),
            "median": float(np.median(estimates[:, i])),
            "spread": float(estimates[:, i].std(ddof=1)),
            "error_of_mean": float(estimates[:, i].std(ddof=1) / np.sqrt(n)),
            "z_mean": float(np.nanmean(z[:, i])),
            "z_spread": float(np.nanstd(z[:, i], ddof=1)),
            "coverage": share,
            "coverage_error": float(np.sqrt(0.95 * 0.05 / n)),
            "central_95": np.quantile(estimates[:, i], [0.025, 0.975]).tolist(),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalogues", type=int, default=300)
    args = parser.parse_args()
    runs = [("stationary", 2000.0), ("stationary", 8000.0), ("drift", 8000.0), ("blind", 8000.0)]
    result: dict[str, object] = {
        "truth": asdict(TRUTH),
        "law": asdict(LAW),
        "branching_ratio": branching_ratio(TRUTH, LAW),
        "background_steps": STEPS,
        "runs": [],
    }
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 3)) as pool:
        for kind, length in runs:
            jobs = [(kind, length, seed) for seed in range(args.catalogues)]
            rows = list(pool.map(one, jobs, chunksize=5))
            result["runs"].append({"kind": kind, "days": length, **summary(rows)})  # type: ignore[attr-defined]
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
