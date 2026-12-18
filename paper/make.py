"""Turns results/*.json into everything the paper and README take from them.

    python paper/make.py                  # stops at a sentence that the results contradict
    python paper/make.py --numbers-only   # warns instead, for results from a newer download

Writes paper/results.tex (one LaTeX macro per number), paper/tables/*.tex, two figures and the
block of results in README.md. No result is typed by hand. Sentences that make a claim without a
number are backed by ``require``: if new results contradict one, this script stops and the sentence
has to be changed.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import binom

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LAWS = ("empirical", "plain", "tapered")
LAW_COLORS = {"empirical": ORANGE, "plain": YELLOW, "tapered": AQUA}

macros: dict[str, str] = {}
CHECK = "--numbers-only" not in sys.argv


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def require(holds: bool, claim: str) -> None:
    if not holds:
        text = f"the paper says something these results do not support: {claim}"
        if CHECK:
            raise SystemExit(text)
        print("warning:", text)


def put(name: str, value: str | int) -> None:
    if not name.isalpha() or name in macros:
        raise ValueError(f"bad or repeated macro name: {name}")
    macros[name] = f"{value:,}".replace(",", "{,}") if isinstance(value, int) else value


def num(x: float, digits: int) -> str:
    """With a proper minus sign, and never a negative zero."""
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def signed(x: float, digits: int) -> str:
    return ("+" if float(f"{x:.{digits}f}") > 0 else "") + num(x, digits)


def span(m: dict[str, float], digits: int, scale: float = 1) -> str:
    return f"{num(scale * m['low'], digits)} to {num(scale * m['high'], digits)}"


def percent(x: float, digits: int = 1) -> str:
    return num(100 * x, digits) + r"\%"


def day(text: str) -> str:
    return f"{date.fromisoformat(text):%-d %B %Y}"


def table(name: str, rows: list[list[str]]) -> None:
    (HERE / "tables").mkdir(exist_ok=True)
    body = "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    (HERE / "tables" / f"{name}.tex").write_text(body)


# -- numbers --------------------------------------------------------------------------------------


def data(c: dict[str, Any]) -> None:
    require([e["b_stability"] for e in c["eras"][-2:]] == [5.4, 5.4], "5.4 after 2005")
    put("rowsAll", c["download"]["rows"])
    put("notQuakes", c["download"]["not_earthquake"])
    law = c["law"][0]
    put("lawEvents", law["n"])
    put("bPlain", num(law["plain"]["b"], 2))
    put("bUnrounded", num(law["b_if_rounding_is_ignored"], 2))
    put("cornerMag", num(law["tapered"]["corner"], 1))
    put("cornerLow", num(law["tapered"]["corner_interval"][0], 1))
    require(law["tapered"]["corner_interval"][1] == np.inf, "no upper limit for the corner")
    require(all(e["goodness_of_fit"] <= 5.0 for e in c["eras"]), "complete at 5.0 in every era")
    first = c["after_large"][-1]["since"][0]
    cuts = [first[k] for k in ("max_curvature", "goodness_of_fit", "b_stability")]
    put("earlyLow", num(min(cuts), 1))
    put("earlyHigh", num(max(cuts), 1))
    put("hugeShocks", c["after_large"][-1]["shocks"])
    table(
        "eras",
        [
            [
                f"{e['from'][:4]}--{int(e['to'][:4]) - 1}",
                *(f"{e['per_year'][k]:,.0f}".replace(",", "{,}") for k in ("4.5", "5", "6")),
                num(e["per_year"]["7"], 1),
                *(
                    "--" if e[k] is None else num(e[k], 1)
                    for k in ("max_curvature", "goodness_of_fit", "b_stability")
                ),
                percent(e["types_from_5"].get("mb", 0) / sum(e["types_from_5"].values()), 0),
            ]
            for e in c["eras"]
        ],
    )


def model(f: dict[str, Any], r: dict[str, Any]) -> None:
    put("variants", len(f["choice"]))
    put("lawVariants", len(f["law_choice"]))
    scores = [c["score_per_event"] for c in f["choice"]]
    put("choiceSpread", num(max(scores) - min(scores), 3))
    final = next(x for x in f["final"] if x["from_year"] == f["chosen"]["start"])
    put("fitStart", str(f["chosen"]["start"]))
    put("lawStart", str(f["chosen"]["law_start"]))
    put("fitEvents", final["events"])
    require(final["at_bound"] == ["mu"], "the background ends at its edge")
    q = final["parameters"]
    table(
        "fit",
        [
            [
                rf"${s}$",
                num(q[n]["value"], d),
                f"{num(q[n]['low'], d)} to {num(q[n]['high'], d)}",
            ]
            for n, s, d in (("k", "k", 4), ("alpha", r"\alpha", 2), ("c", "c", 4), ("p", "p", 3))
        ],
    )
    put("pFit", num(q["p"]["value"], 3))
    res = final["residuals"]
    put("ksP", num(res["ks_p"], 2))
    put("lagCorrelation", num(res["lag_correlation"], 3))
    require(res["lag_p"] < 1e-6 and res["path_p"] < 1e-6, "correlation and path are rejected")
    put("fastMs", num(1000 * final["evaluation_seconds"]["fast"], 0))
    put("slowSeconds", num(final["evaluation_seconds"]["all_pairs"], 0))
    worst = max(abs(x["fast_minus_slow"]) for x in f["final"])
    put("fastError", rf"$10^{{{int(np.ceil(np.log10(worst)))}}}$")

    put("catalogues", r["runs"][0]["catalogues"])
    still = [x for x in r["runs"] if x["kind"] == "stationary"]
    cover = [x[n]["coverage"] for x in still for n in ("mu", "k", "alpha", "c", "p")]
    put("coverLow", percent(min(cover), 0))
    put("coverHigh", percent(max(cover), 0))
    drift, blind = (next(x for x in r["runs"] if x["kind"] == k) for k in ("drift", "blind"))
    put("truthP", num(r["truth"]["p"], 1))
    put("driftP", num(drift["p"]["median"], 2))
    put("truthAlpha", num(r["truth"]["alpha"], 1))
    put("blindAlpha", num(blind["alpha"]["median"], 2))
    put("truthMu", num(r["truth"]["mu"], 1))
    put("driftMu", num(drift["mu"]["median"], 1))


def method(f: dict[str, Any]) -> None:
    z = [abs(x) for c in f["cases"].values() for x in c["z"]]
    put("checkDays", f["draws_per_case"] * len(f["cases"]))
    put("checkCases", len(f["cases"]))
    put("checkWorst", num(max(z), 1))
    put("checkCompared", len(z))
    used = str(f["grid_points_used"])
    worst = max(c["largest_grid_error"][used] for c in f["cases"].values())
    put("gridError", rf"$2\times10^{{{int(np.floor(np.log10(worst)))}}}$")
    require(worst <= 2 * 10 ** np.floor(np.log10(worst)), "rounded grid error")
    put("gridPoints", f["grid_points_used"])
    s = f["seconds"]
    put("solveMs", num(1000 * s["solve_once_per_model"], 1))
    put("dayMs", num(1000 * s["one_simulated_day"], 1))
    put("allDays", f["days"])
    put(
        "allDaysMs",
        num(1000 * (s["memory_of_the_history_for_all_days"] + s["forecasts_for_all_days"]), 0),
    )


def test_years(
    a: dict[str, Any], b: dict[str, Any], choice: dict[str, Any], late: dict[str, Any]
) -> None:
    put("testDays", a["days"])
    put("testEvents", a["events"])
    put("testFirst", day(a["first"]))
    put("testLast", day(a["last"]))
    g = a["gain"]
    names = {"B1": "BOne", "B2": "BTwo", "B3": "BThree", "frozen": "Frozen"}
    for k, n in names.items():
        m = g[f"etas_minus_{k}"]
        digits = 4 if k == "frozen" else 3
        put(f"gain{n}", num(m["value"], digits))
        put(f"gainRange{n}", span(m, digits))
    require(all(g[f"etas_minus_{k}"]["low"] > 0 for k in ("B1", "B2", "B3")), "beats all three")
    require(g["etas_minus_frozen"]["low"] < 0 < g["etas_minus_frozen"]["high"], "frozen as good")
    ratio = g["etas_minus_B3"]["value"] / g["etas_minus_B2"]["value"]
    require(0.4 < ratio < 0.6, "about half")
    put("gainPercent", percent(np.expm1(g["etas_minus_B2"]["value"]), 1))
    put("gainPercentBThree", percent(np.expm1(g["etas_minus_B3"]["value"]), 1))
    labels = {
        "etas": "ETAS, refitted each year",
        "frozen": "ETAS, fitted once (to 2015)",
        "B3": "B3: share of past days",
        "B2": "B2: Poisson, last 365 days",
        "B1": r"B1: Poisson, since \fitStart{}",
    }
    table(
        "gain",
        [
            [
                label,
                num(a["mean_log_score"][k], 4),
                "--" if k == "etas" else num(g[f"etas_minus_{k}"]["value"], 4),
                "--" if k == "etas" else span(g[f"etas_minus_{k}"], 4),
            ]
            for k, label in labels.items()
        ],
    )
    years = a["gain_by_year"]
    put("yearsAll", len(years))
    put("yearsBTwo", sum(y["minus_B2"] > 0 for y in years))
    put("yearsBThree", sum(y["minus_B3"] > 0 for y in years))
    table(
        "strikes",
        [
            [
                num(s["strike"], 1),
                f"{s['days_reached']:,}".replace(",", "{,}"),
                percent(s["seen"]),
                percent(s["forecast"]["etas"]),
                percent(s["forecast"]["B2"]),
                percent(s["forecast"]["B3"]),
                signed(1000 * s["brier_etas_minus_B2"]["value"], 1),
                span(s["brier_etas_minus_B2"], 1, 1000),
                signed(1000 * other["value"], 1),
                span(other, 1, 1000),
            ]
            for s, other in zip(a["strikes"], late["brier_etas_minus_B3"], strict=True)
        ],
    )
    clear = [s["strike"] for s in a["strikes"] if s["brier_etas_minus_B2"]["high"] < 0]
    require(clear == [5.2, 5.4, 5.6, 5.8, 6.0, 6.2], "clear Brier advantage up to 6.2 only")
    clear = [s["strike"] for s in late["brier_etas_minus_B3"] if s["high"] < 0]
    require(clear == [5.6, 5.8], "clear Brier advantage over B3 at 5.6 and 5.8 only")
    low = [s["strike"] for s in a["strikes"] if s["seen_minus_forecast"]["low"] > 0]
    require(low == [5.2, 5.4], "forecast too low at 5.2 and 5.4 only")
    require(all(s["seen_minus_forecast"]["high"] > 0 for s in a["strikes"]), "never too high")
    for s, n in zip(a["strikes"][:2], ("A", "B"), strict=True):
        put(f"low{n}", num(100 * s["seen_minus_forecast"]["value"], 1))
    put("daysSeven", a["strikes"][-1]["days_reached"])
    require(
        a["mean_log_score"]["B3"] > max(a["mean_log_score"][k] for k in ("B1", "B2")),
        "B3 is the toughest of the three",
    )
    shock = late["gain_over_B3_by_recent_shock"]
    put("shockDays", a["gain_over_B2_by_recent_shock"][-1]["days"])
    for row, n in ((shock[-1], "shock"), (shock[0], "quiet")):
        put(f"{n}ShareDays", percent(row["share_of_days"], 0))
        put(f"{n}ShareGain", percent(row["share_of_total_gain"], 0))
        put(f"{n}GainBThree", num(row["gain"], 3))
    require(shock[0]["gain"] < shock[1]["gain"] < shock[2]["gain"], "the gain sits at clusters")
    starts = {x["start"]: x["minus_B2"] for x in late["start_years"]}
    put("startLow", num(min(starts.values()), 4))
    put("startHigh", num(max(starts.values()), 4))
    require(min(starts, key=starts.__getitem__) == 2000, "the chosen start year gains least")
    roll = {x["window"]: x["gain"] for x in late["rolling_shares"]}
    put("rollLow", num(roll[1825]["value"], 3))
    put("rollLowRange", span(roll[1825], 3))
    put("rollHigh", num(roll[730]["value"], 3))
    require(
        all(roll[1825]["value"] <= x["value"] <= roll[730]["value"] for x in roll.values()),
        "windows",
    )
    require(all(x["low"] > 0 for x in roll.values()), "ahead of every window")
    sim = late["simulated_years"]
    put("simYears", sim["years"])
    put("simCover", percent(sim["coverage"], 0))
    put(
        "yearAhead",
        " to ".join(
            f"{round(x):,}".replace(",", "{,}") for x in sim["range_at_the_start_of_the_year"]
        ),
    )
    put("twoByChance", percent(float(binom.sf(1, len(a["counts"]), 0.05)), 0))
    out = [c for c in a["counts"] if not c["low"] <= c["seen"] <= c["high"]]
    put("countsAll", len(a["counts"]))
    require([c["year"] for c in out] == [2020, 2021], "two years outside, 2020 and 2021")
    for c, n in zip(out, ("A", "B"), strict=True):
        put(f"count{n}", c["seen"])
        put(f"countRange{n}", f"{c['low']:,} to {c['high']:,}".replace(",", "{,}"))
    long = [c["coverage"] for c in b["cases"] if c["days"] == a["days"]]
    short = [c["coverage"] for c in b["cases"] if c["days"] != a["days"]]
    put("bootLow", percent(min(long), 0))
    put("bootHigh", percent(max(long), 0))
    put("bootShortLow", percent(min(short), 0))
    put("bootShortHigh", percent(max(short), 0))
    m = choice["gain"]["etas_minus_B2"]
    put("choiceGain", num(m["value"], 3))
    put("choiceGainRange", span(m, 3))


def revisions(r: dict[str, Any]) -> None:
    put("verEvents", r["events"])
    put("verVersions", r["versions"])
    require(r["rebuilt_magnitude_equals_catalogue"] == r["events"], "every magnitude rebuilt")
    small, large = r["delay_minutes"]["final_below_5.5"], r["delay_minutes"]["final_5.5_or_more"]
    put("delaySmall", num(small["median"], 0))
    put("delaySmallDays", num(small["q90"] / 1440, 0))
    put("delayLarge", num(large["median"], 0))
    put("delayLargeNinety", num(large["q90"], 0))
    put("delayLargeWorst", num(large["largest"] / 1440, 0))
    late = r["published_after_a_day"]
    put("lateEvents", late["events"])
    put("lateFive", late["of_5_or_more"])
    put("lateCodeDays", num(late["code_issued_days_after_origin_median"], 0))
    put("lateCodeShare", percent(late["share_of_codes_issued_over_a_day_after"], 0))
    require(r["magnitude_after_a_day_depends_on_the_clock"] == 0, "both clocks agree")
    for key, n in (("all", "All"), ("before_october", "Old")):
        c = r["changes"][key]
        put(f"change{n}Events", c["events"])
        put(f"change{n}Same", percent(c["unchanged"], 0))
        put(f"change{n}One", percent(c["by_one_tenth"], 0))
        put(f"change{n}Two", percent(c["by_two_or_more"], 0))
        put(f"change{n}Mean", num(c["mean_in_tenths"] / 10, 3))
    c = r["changes"]["all"]
    put("roseToFive", c["rose_to_5"])
    put("fellBelowFive", c["fell_below_5"])
    steps = [int(k) for k in c["final_minus_first"]]
    put("stepLow", num(min(steps) / 10, 1))
    put("stepHigh", num(max(steps) / 10, 1))
    edge = r["final_4.5_to_4.6"]
    put("edgeEvents", edge["events"])
    put("edgeOnce", edge["once_5_or_more"])
    put("deletedAll", r["deleted"]["events"])
    put("deletedTwins", r["deleted"]["with_a_twin"])
    ghosts = r["deleted"]["without_a_twin_of_5_or_more"]
    require(
        len(ghosts) == 2 and all(g["mag"] == 7 and g["time"][:10] == "2026-10-24" for g in ghosts),
        "one false M7.0 report under two codes",
    )
    require(all(g["removed"][:13] == "2026-10-26 15" for g in ghosts), "removed after 2.5 days")
    require(
        r["changes"]["before_october"]["by_two_or_more"] > c["by_two_or_more"],
        "older ones changed more",
    )
    put("verDays", r["days"])
    table(
        "outcomes",
        [
            [
                "end of the day"
                if o["hours_after_the_day"] == 0
                else f"{o['hours_after_the_day']} hours later",
                str(o["days_in_another_class"]),
                str(o["strikes_reached_then_not_now"]),
                str(o["strikes_reached_now_not_then"]),
            ]
            for o in r["outcomes"]
            if o["with_deleted_events"]
        ],
    )
    pairs = {
        (o["hours_after_the_day"], o["with_deleted_events"]): o["strikes_reached_then_not_now"]
        for o in r["outcomes"]
    }
    require(all(pairs[h, True] - pairs[h, False] == 1 for h in (0, 5, 15)), "one strike")
    five = next(
        o for o in r["outcomes"] if o["hours_after_the_day"] == 5 and o["with_deleted_events"]
    )
    put("classDays", five["days_in_another_class"])
    put("classShare", percent(five["days_in_another_class"] / r["days"], 0))
    shown, missing = r["forecasts"]["as_public"], r["forecasts"]["without_unpublished"]
    put("revMean", num(max(s["mean_absolute"] for s in shown["strikes"]), 3))
    put("revMax", num(max(s["largest"] for s in shown["strikes"]), 2))
    put("revBias", num(max(abs(s["mean"]) for s in shown["strikes"]), 3))
    put("revDays", shown["days_with_a_difference_over_0.01"])
    put("revScore", num(shown["log_score_minus_download"]["value"], 4))
    put("revScoreRange", span(shown["log_score_minus_download"], 4))
    put("missScore", num(missing["log_score_minus_download"]["value"], 4))
    put("missMax", num(max(s["largest"] for s in missing["strikes"]), 2))
    m = shown["log_score_minus_download"]
    require(m["low"] < 0 < m["high"], "no clear loss of score")


def layer(c: dict[str, Any], p: dict[str, Any]) -> None:
    rows = {(r["law"], r["start"]): r for r in c["bond"]}
    main = c["main_load"]
    load_ = c["loads"][main]
    put("wangPrice", num(load_["price"], 3))
    put("wangFreedom", load_["freedom"])
    table(
        "bond",
        [
            [
                law,
                percent(r["chance_of_any_loss"], 0),
                percent(r["expected_loss"], 0),
                percent(r["spread_without_load"]),
                percent(r["spread"][main]),
                f"{percent(min(r['spread'].values()))} to {percent(max(r['spread'].values()))}",
                num(r["multiple"][main], 1),
            ]
            for law, start in [*((x, "end_of_data") for x in LAWS), ("count since 1973", "burn")]
            for r in [rows[law, start]]
        ],
    )
    best = rows["tapered", "end_of_data"]
    put("bondPlain", percent(best["spread_without_load"]))
    middle = rows["plain", "end_of_data"]
    put("bondMiddle", percent(middle["spread_without_load"]))
    burn = rows["count since 1973", "burn"]
    put("bondBurn", percent(burn["spread_without_load"]))
    added = [100 * (r["spread"][main] - r["spread_without_load"]) for r in (best, middle, burn)]
    put("loadLow", num(min(added), 0))
    put("loadHigh", num(max(added), 0))
    heavy = rows["empirical", "end_of_data"]["spread_without_load"]
    error = 100 * (heavy - best["spread_without_load"])
    put("lawError", num(error, 0))
    plain = [100 * r["spread_without_load"] for r in (best, middle, burn)]
    require(max(plain) - min(plain) < min(added), "among laws that fit, the load matters more")
    require(error > max(added), "the daily law costs more than the load")
    require(min(best["spread"].values()) == best["spread"][main], "ours is the lowest load")
    put("bondSameMean", percent(rows["tapered", "poisson_same_mean"]["spread_without_load"]))
    put("meanCounts", round(c["events_expected_by_year_end"]["tapered"][-1]))
    put("poissonYear", round(c["poisson_events_per_year"]))
    put("shockWait", num(c["minutes_from_the_largest_to_the_start"], 0))
    require(c["events_at_each_level_since_1973"][0] == c["losses_since_1973"] == 6, "all six hit")
    put("bondHeavy", percent(rows["empirical", "end_of_data"]["spread_without_load"]))
    after = rows["tapered", "after_the_largest"]
    put("bondAfter", percent(after["spread_without_load"]))
    put("bondPoisson", percent(rows["tapered", "poisson"]["spread_without_load"]))
    put("largestTest", num(c["largest_of_test_years"], 1))
    require(abs(after["spread_without_load"] - best["spread_without_load"]) < 0.005, "small")
    top = c["digital"][0]
    require(top["loaded"]["empirical"][main] < top["chance"]["empirical"], "load below chance")
    put("sureChance", percent(top["chance"]["empirical"]))
    put("sureLoaded", percent(top["loaded"]["empirical"][main]))
    checks = {t["level"]: t for t in c["tail_check"]}
    t = checks[8.5]
    put("tailSeen", t["seen"])
    put("tailRange", f"{num(t['low'], 1)} to {num(t['high'], 1)}")
    for law in LAWS:
        put(f"tail{law.capitalize()}", num(t["expected"][law], 0))
        chance = next(d for d in c["digital"] if d["level"] == 8.5)["chance"][law]
        put(f"year{law.capitalize()}", percent(chance, 0))
    put("tailYears", num(c["years_of_catalogue"], 0))
    inside = {
        law: [k for k, x in checks.items() if x["low"] <= x["expected"][law] <= x["high"]]
        for law in LAWS
    }
    require(inside["empirical"] == [7.0, 7.5], "the empirical law fits up to 7.5 only")
    require(inside["tapered"] == inside["plain"] == [8.0, 8.5, 9.0], "the others from 8.0 only")
    put(
        "gridBond",
        rf"$10^{{{int(np.ceil(np.log10(c['largest_relative_change_with_half_the_grid'])))}}}$",
    )

    gaps = {s["strike"]: s["detectable_gap"] for s in p["strikes"]}
    blind = [s["strike"] for s in p["strikes"] if s["detectable_gap"] > s["frequency"]]
    put("blindStrikes", " and ".join(num(x, 1) for x in blind))
    require(len(blind) == 2, "two strikes where a low price cannot be noticed")
    put("powerDays", p["days"])
    put("gapWorst", num(max(gaps.values()), 2))
    put("gapBest", num(min(gaps.values()), 2))
    put("gapWorstStrike", num(max(gaps, key=gaps.__getitem__), 1))
    put("gapBestStrike", num(min(gaps, key=gaps.__getitem__), 1))
    put("oddsHigh", num(p["detectable_odds_factor"]["too_high"], 1))
    put("oddsLow", num(1 / p["detectable_odds_factor"]["too_low"], 1))


def market(b: dict[str, Any]) -> None:
    """Part B: forecasts against the prices of the daily ladder."""
    require(not b["dry_run"], "a real run")
    put("mkDays", b["days"])
    put("mkFirst", day(b["first"]))
    put("mkLast", day(b["last"]))
    put("mkMarkets", b["markets"])
    d = b["data"]
    put("mkCandles", d["hour_candles"])
    put("mkYes", d["settled_yes"])
    put("mkYesDays", d["days_with_a_yes"])
    require(d["not_settled"] == [] and d["candles_stored_twice"] == 0, "clean data")
    require(d["quotes_not_whole_cents"] == 0, "whole cents")
    st = b["settlement"]
    put("mkEarly", st["markets_closed_a_minute_or_more_before_the_end_of_their_day"])
    down, public = st["disagree_with"]["download"], st["disagree_with"]["public_at_expected_expiry"]
    put("mkDisagreeDownload", len(down))
    put("mkDisagreePublic", len(public))
    put("mkDisagreeDownloadDays", len({x["day"] for x in down}))
    require(
        [(x["day"], x["strike"], x["settled"], x["largest_there"]) for x in public]
        == [("2026-09-02", 6.0, "yes", 5.9), ("2026-09-02", 6.2, "yes", 5.9),
            ("2026-10-24", 7.0, "no", 7.0)],
        "two strikes of 2 September and the false M7.0",
    )  # fmt: skip
    higher = sum(x["settled"] == "yes" and x["largest_there"] * 10 < x["strike"] * 10 for x in down)
    put("mkSettledHigher", higher)
    require(higher > len(down) / 2, "most disagreements: the settlement saw a larger value")
    require(st["yes_above_a_no_on_the_same_day"] == 0, "settlements fall with the strike")

    a = b["at_00"]
    left = a["left_out"]
    require(set(left) == {"not open", "no bid"}, "two reasons at 00:00")
    put("mkNotOpen", left["not open"])
    put("mkNoBid", left["no bid"])
    s = a["score"]
    put("mkCounted", s["strikes_counted"])
    put("mkCountedDays", s["days_with_a_counted_strike"])
    require(a["days_without_a_counted_strike"] == [b["first"]], "the first day opened late")
    m = s["model_minus_mid_per_day"]
    put("mkScore", num(m["value"], 2))
    put("mkScoreRange", span(m, 2))
    require(m["low"] < 0 < m["high"], "the interval of the primary number includes zero")
    put("mkBetterDays", s["days_model_better"])
    put("mkLogModel", num(s["model_log_score_per_day"], 2))
    put("mkLogMid", num(s["mid_log_score_per_day"], 2))
    v = a["score_variants"]
    for name, key in (
        ("Download", "download"),
        ("NoCut", "no_cut"),
        ("BTwo", "B2"),
        ("BThree", "B3"),
    ):
        put(f"mkScore{name}", num(v[key]["model_minus_mid_per_day"]["value"], 2))
        put(f"mkScoreRange{name}", span(v[key]["model_minus_mid_per_day"], 2))
        require(v[key]["strikes_counted"] == s["strikes_counted"], "same strikes")
    b3 = v["B3"]["model_minus_mid_per_day"]["value"]
    require(abs(b3 - m["value"]) < 0.1 * m["value"], "counting days does about as well")
    require(abs(v["B2"]["model_minus_mid_per_day"]["value"]) < 0.1 * m["value"], "B2 near zero")
    for k in ("download", "no_cut"):
        require(abs(v[k]["model_minus_mid_per_day"]["value"] - m["value"]) < 0.02, "variants agree")
    put("mkMagChange", num(a["model_change_from_magnitudes"], 2))

    g = a["gap"]
    put("mkGap", num(g["pooled"]["value"], 3))
    put("mkGapRange", span(g["pooled"], 3))
    put("mkGapDownload", num(a["gap_download"]["pooled"]["value"], 3))
    rows = g["by_strike"]
    above = [r for r in rows if r["mid_minus_model"]["low"] > 0]
    require([r["strike"] for r in rows if r not in above] == [5.2], "all but 5.2 above")
    require(rows[0]["mid_minus_model"]["low"] < 0 < rows[0]["mid_minus_model"]["high"], "5.2")
    put("mkGapLowest", num(rows[0]["mid_minus_model"]["value"], 3))
    top = max(rows, key=lambda r: r["mid_minus_model"]["value"])
    put("mkGapMax", num(top["mid_minus_model"]["value"], 3))
    put("mkGapMaxStrike", num(top["strike"], 1))
    seven = rows[-1]
    put("mkMidSeven", num(seven["mean_mid"], 3))
    put("mkModelSeven", num(seven["mean_model"], 3))
    put("mkSeenSeven", num(seven["share_settled_yes"], 3))
    require(seven["share_settled_yes"] < seven["mean_model"] < seven["mean_mid"], "order at 7.0")
    six = next(r for r in rows if r["strike"] == 6.4)
    put("mkMidSixFour", num(six["mean_mid"], 3))
    put("mkModelSixFour", num(six["mean_model"], 3))
    put("mkSeenSixFour", num(six["share_settled_yes"], 3))
    require(six["mean_model"] < six["share_settled_yes"] < six["mean_mid"], "order at 6.4")
    spreads = [x["median"] for x in a["shape"]["spread"]]
    put("mkSpreadLow", num(min(spreads), 2))
    put("mkSpreadHigh", num(max(spreads), 2))
    means = [x["mean"] for x in a["shape"]["spread"]]
    excess = [r["mid_minus_model"]["value"] - h / 2 for r, h in zip(rows, means, strict=True)]
    outside = [r["strike"] for r, e in zip(rows, excess, strict=True) if e > 0]
    require(outside == [6.8], "the gap exceeds half the mean spread at 6.8 only")
    put("mkOverBy", num(max(excess), 3))
    put("mkHalfSpread", num(g["mean_half_spread"], 3))
    require(g["mean_half_spread"] > g["pooled"]["high"], "half the spread exceeds the gap")
    between = [r["strike"] for r in rows if r["mean_bid"] < r["mean_model"] < r["mean_ask"]]
    require(between == [r["strike"] for r in rows if r["strike"] != 6.8], "inside but at 6.8")
    eight = next(r for r in rows if r["strike"] == 6.8)
    put("mkBelowBid", num(eight["mean_bid"] - eight["mean_model"], 3))
    high = [r for r in rows if r["strike"] >= 6.4]
    require(all(abs(r["mean_model"] - r["mean_bid"]) < 0.006 for r in high), "near the bid")
    require(
        all(r["share_settled_yes"] >= r["mean_bid"] for r in high[:3]), "settled at or above bid"
    )
    inside_share = [r["share_model_inside_the_quotes"] for r in rows]
    put("mkInsideLow", percent(min(inside_share), 0))
    put("mkInsideHigh", percent(max(inside_share), 0))
    sh = a["shape"]
    put("mkRises", sh["mid_rises"])
    put("mkPairs", sh["neighbour_pairs"])
    put("mkRiseDays", sh["days_with_a_rise"])
    put("mkEqual", sh["mid_equal"])

    p = a["profit"]
    put("mkTrades", p["trades"])
    put("mkYesTrades", p["yes_trades"])
    put("mkTradeDays", p["days_with_a_trade"])
    put("mkProfit", num(p["total"], 2))
    put("mkFees", num(p["fees_paid"], 2))
    put("mkProfitDay", num(p["per_day"]["value"], 3))
    put("mkProfitRange", span(p["per_day"], 2))
    named = {"Zero": a["profit_margins"][0], "Five": a["profit_margins"][1],
             "Later": a["profit_quotes_one_hour_later"], "Download": a["profit_download"]}  # fmt: skip
    require(named["Zero"]["margin"] == 0 and named["Five"]["margin"] == 0.05, "margins")
    for name, x in [("", p), *named.items()]:
        require(x["per_day"]["low"] < 0 < x["per_day"]["high"], f"no profit {name} at 00:00")
        if name:
            put(f"mkTrades{name}", x["trades"])
            put(f"mkProfit{name}", num(x["total"], 2))
            put(f"mkProfitRange{name}", span(x["per_day"], 2))
    require(named["Zero"]["total"] < 0, "no margin loses")
    put("mkLossZero", num(-named["Zero"]["total"], 2))
    later = a["left_out_one_hour_later"]
    put("mkClosedLater", later.get("closed", 0))

    table(
        "market",
        [
            [
                num(r["strike"], 1),
                str(r["days"]),
                num(r["mean_bid"], 3),
                num(r["mean_mid"], 3),
                num(r["mean_ask"], 3),
                num(r["mean_model"], 3),
                num(r["share_settled_yes"], 3),
                signed(r["mid_minus_model"]["value"], 3),
                span(r["mid_minus_model"], 3),
                signed(sc["mean"]["value"], 3),
                signed(t["total"], 2),
            ]
            for r, sc, t in zip(rows, s["by_strike"], p["by_strike"], strict=True)
        ],
    )
    moments = [{"hour": 0, "score": s, "gap": g, "profit": p, "reached": 0}, *b["secondary"]]
    table(
        "moments",
        [
            [
                f"{x['hour']:02d}:00",
                f"{x['score']['strikes_counted']:,}".replace(",", "{,}"),
                str(x["reached"]),
                signed(x["score"]["model_minus_mid_per_day"]["value"], 2),
                span(x["score"]["model_minus_mid_per_day"], 2),
                signed(x["gap"]["pooled"]["value"], 3),
                str(x["profit"]["trades"]),
                signed(x["profit"]["per_day"]["value"], 3),
                span(x["profit"]["per_day"], 2),
            ]
            for x in moments
        ],
    )
    later_rows = b["secondary"]
    require(all(x["profit"]["per_day"]["low"] > 0 for x in later_rows), "later moments gain")
    require(
        all(x["profit"]["yes_trades"] < 0.1 * x["profit"]["trades"] for x in later_rows),
        "nearly all No",
    )
    require(all(x["reached"] - x["reached_and_settled_yes"] <= 1 for x in later_rows), "reached")
    put("mkSecondaryNo", sum(x["profit"]["trades"] - x["profit"]["yes_trades"] for x in later_rows))
    put("mkSecondaryTrades", sum(x["profit"]["trades"] for x in later_rows))
    gains = [x["profit"]["per_day"]["value"] for x in later_rows]
    put("mkLaterLow", num(min(gains), 2))
    put("mkLaterHigh", num(max(gains), 2))
    noon = next(x for x in later_rows if x["hour"] == 12)["score"]["model_minus_mid_per_day"]
    require(noon["low"] > 0, "the score at 12:00 excludes zero")
    require(
        sum(x["score"]["model_minus_mid_per_day"]["low"] > 0 for x in later_rows) == 1, "only 12"
    )

    r = b["after_review"]
    put("mkScoreTotal", num(r["score_total"], 1))
    put("mkTenDays", num(r["largest_sum_over_10_days_in_a_row"], 1))
    put("mkTenStart", day(r["those_10_days_start"]))
    require(r["largest_sum_over_10_days_in_a_row"] > 0.5 * r["score_total"], "ten days carry most")
    once = r["copies_counted_once"]
    require(
        len(r["deleted_events_without_twin"]) - len(r["kept_when_copies_among_deleted_count_once"])
        == 1,
        "one copy",
    )
    put("mkOnceScore", num(once["score"]["value"], 2))
    put("mkOnceScoreRange", span(once["score"], 2))
    put("mkOnceProfit", num(once["profit"]["total"], 2))
    require(once["score"]["low"] < 0 < once["score"]["high"], "still includes zero")
    nb = r["no_bid_at_00"]
    require(nb["strikes"] == left["no bid"], "same count")
    put("mkNoBidSeven", nb["at_7.0"])
    put("mkNoBidNo", nb["settled_no"])

    ladders = {e["event"]: e for e in b["ladders"]}
    nov, dec = ladders["KXBIGGESTQUAKEMONTH-30NOV26"], ladders["KXBIGGESTQUAKEMONTH-31DEC26"]
    year = ladders["KXBIGGESTQUAKEY-2027"]

    def quoted(e: dict[str, Any]) -> list[dict[str, Any]]:
        return [r for r in e["strikes"] if isinstance(r["mid"], float)]

    close = max(abs(r["mid"] - r["model"]["empirical"]) for r in quoted(nov))
    put("mkNovClose", num(close, 3))
    put("mkNovDay", day(nov["moment"]))
    put("mkDecDay", day(dec["moment"]))
    seven_nov = next(r for r in nov["strikes"] if r["strike"] == 7.0)
    put("mkNovMid", num(seven_nov["mid"], 2))
    put("mkNovEmpirical", num(seven_nov["model"]["empirical"], 2))
    put("mkNovPlain", num(seven_nov["model"]["plain"], 2))
    put("mkNovTapered", num(seven_nov["model"]["tapered"], 2))
    put("mkNovTop", num(max(r["strike"] for r in nov["strikes"] if r["settled"] == "yes"), 1))
    over = max(r["model"]["empirical"] - r["mid"] for r in quoted(dec))
    put("mkDecOver", num(over, 2))
    require(all(r["model"]["empirical"] >= r["mid"] for r in quoted(dec)), "Dec model above")
    for law in ("plain", "tapered"):
        require(all(r["model"][law] < r["mid"] for r in quoted(nov) + quoted(dec)), f"{law} below")
    require(not quoted(year), "no bid for the year at its first midnight")


# -- figures --------------------------------------------------------------------------------------


def style(axis: Any, title: str) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    axis.set_title(title, loc="left", color=INK, fontsize=10)


def headline(a: dict[str, Any], late: dict[str, Any]) -> None:
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.1), layout="constrained", width_ratios=[1, 1.25]
    )
    style(left, "Gain in log score per day, 95% interval")
    names = {
        "B1": "Poisson,\nsince 2000",
        "B2": "Poisson,\nlast 365 days",
        "B3": "share of\npast days",
    }
    for y, (k, _) in enumerate(reversed(names.items())):
        m = a["gain"][f"etas_minus_{k}"]
        left.plot([m["low"], m["high"]], [y, y], color=BLUE, lw=2.5, solid_capstyle="round")
        left.plot(m["value"], y, "o", color=BLUE, ms=7)
    left.axvline(0, color=INK, lw=0.9)
    left.set_yticks(range(3), list(reversed(names.values())))
    left.set_ylim(-0.6, 2.6)
    left.set_xlabel(
        "ETAS minus the baseline; right of zero, ETAS is better", color=MUTED, fontsize=8
    )
    style(right, "Brier score, ETAS minus the baseline, 95% interval")
    strikes = [x["strike"] for x in a["strikes"]]
    sets = (
        ("Poisson, last 365 days", BLUE, -0.035, [x["brier_etas_minus_B2"] for x in a["strikes"]]),
        ("share of past days", ORANGE, 0.035, late["brier_etas_minus_B3"]),
    )
    for label, color, shift, values in sets:
        for x, m in zip(strikes, values, strict=True):
            clear = m["high"] < 0
            right.plot(
                [x + shift] * 2, [1000 * m["low"], 1000 * m["high"]], color=color, lw=2, zorder=2
            )
            right.plot(
                x + shift, 1000 * m["value"], "o", ms=6, mew=1.5, color=color,
                mfc=color if clear else "white", zorder=3, label=label if x == strikes[2] else None,
            )  # fmt: skip
    right.legend(frameon=False, fontsize=8, loc="lower right")
    right.axhline(0, color=INK, lw=0.9)
    right.set_xticks(strikes)
    right.set_ylabel("thousandths", color=MUTED)
    right.set_xlabel(
        "strike; below zero, ETAS is better; hollow: interval includes zero",
        color=MUTED,
        fontsize=8,
    )
    figure.savefig(HERE / "figures" / "headline.png", dpi=170)
    plt.close(figure)


def tail(c: dict[str, Any]) -> None:
    figure, axis = plt.subplots(figsize=(5.6, 3.1), layout="constrained")
    style(axis, "Events since 1973 at or above a magnitude")
    rows = c["tail_check"]
    x = np.arange(len(rows), dtype=float)
    seen = np.array([r["seen"] for r in rows])
    bars = [seen - [r["low"] for r in rows], [r["high"] for r in rows] - seen]
    axis.errorbar(
        x - 0.21, seen, yerr=bars, fmt="o", color=BLUE, ms=6, lw=2, label="seen, 95% interval"
    )
    for k, law in enumerate(LAWS):
        values = [r["expected"][law] for r in rows]
        axis.plot(
            x - 0.02 + 0.13 * k, values, "sD^"[k], color=LAW_COLORS[law], ms=6, label=f"{law} law"
        )
    axis.set_yscale("log")
    axis.set_xticks(x, [f"{r['level']:.1f}" for r in rows])
    axis.set_xlabel("magnitude", color=MUTED)
    axis.legend(frameon=False, fontsize=8)
    figure.savefig(HERE / "figures" / "tail.png", dpi=170)
    plt.close(figure)


# -- readme ---------------------------------------------------------------------------------------


def readme(tests: int) -> None:
    def m(name: str) -> str:
        text = macros[name].replace("{,}", ",").replace(r"\%", "%").replace("$-$", "\N{MINUS SIGN}")
        require("$" not in text and "\\" not in text, f"{name} is plain text")
        return text

    block = f"""**Answer.** A little better than counting, not in the tail, and not clearly better than market prices. On {m("testDays")} test days ({m("testFirst")} to
{m("testLast")}), an earthquake-cascade model (ETAS) beats the main baseline, a Poisson process with the rate of the last year, by
{m("gainBTwo")} in log score per day (95% interval {m("gainRangeBTwo")}). The rule was written before the test years were scored. To be read with it:

- Against the toughest of three baselines, the plain share of past days, the gain is about half: {m("gainBThree")} ({m("gainRangeBThree")}).
- **From magnitude 6.4 up there is no clear advantage**, and over the share of past days it is clear at 5.6 and 5.8 only. At 5.2 and
  5.4 the forecasts are slightly too low.
- The scores use magnitudes as downloaded in December 2026. For {m("verDays")} days the catalogue was rebuilt as it looked at the time. Of the events
  that were at 5.0 or more, {m("changeAllTwo")} had moved by 0.2 or more since their first value. Forecasts moved by {m("revMean")} on average at the most
  sensitive strike and by {m("revMax")} at most, but the class of the day's largest event, read five hours after the day, was another one on {m("classDays")} days.
- **Against market prices** (a daily ladder on Kalshi, {m("mkDays")} days from {m("mkFirst")} to {m("mkLast")}, rule fixed before any price was compared): the
  model's log score beats that of the mid by {m("mkScore")} per day, but the 95% interval ({m("mkScoreRange")}) includes zero, so it is not called better;
  counting past days does about as well ({m("mkScoreBThree")}). Mids lie above the model by {m("mkGap")} per strike ({m("mkGapRange")}), most at high strikes,
  but on average the model lies between bid and ask at every strike but one, and the gap is smaller than half the spread ({m("mkHalfSpread")}):
  read from the quotes, neither a longshot bias nor a tail premium is supported. Buying one contract at the ask, or No at one minus the bid, when the edge after
  the fee exceeds $0.02 made ${m("mkProfit")} over {m("mkTrades")} trades, ${m("mkProfitDay")} per day ({m("mkProfitRange")}). Secondary runs later in the day
  earn ${m("mkLaterLow")} to ${m("mkLaterHigh")} per day; they are not claimed. For series this short, bootstrap intervals said to be 95% cover only
  {m("bootShortLow")} to {m("bootShortHigh")} of the time.
- The magnitude law that won for the daily ladder must not be carried over to a catastrophe bond: it expects {m("tailEmpirical")} events of M8.5 or more
  since 1973, where {m("tailSeen")} were seen. In the example bond that error is larger than the whole published risk load.

{tests} tests. All {len(load("mutations"))} errors planted in the code are noticed; that list grew together with the tests."""
    path = ROOT / "README.md"
    start, end = "<!-- results: written by paper/make.py -->\n", "\n<!-- end of results -->"
    text = path.read_text()
    a, b = text.index(start) + len(start), text.index(end)
    path.write_text(text[:a] + block + text[b:])


def main() -> None:
    a, c = load("part_a"), load("cat_bond")
    data(load("catalog"))
    model(load("fit"), load("recovery"))
    method(load("forecast_check"))
    late = load("after_review")
    test_years(a, load("bootstrap_coverage"), load("choice_years"), late)
    revisions(load("revisions"))
    layer(c, load("power"))
    market(load("part_b"))
    planted = load("mutations")
    require(all(x["noticed"] for x in planted), "every planted error is noticed")
    eras = load("catalog")["eras"]
    before, after = eras[3]["per_year"], eras[4]["per_year"]
    require(
        1.4 < after["5"] / before["5"] < 1.5 and after["6"] / before["6"] < 1.15, "M5 count jumps"
    )
    loss = -load("revisions")["forecasts"]["as_public"]["log_score_minus_download"]["low"]
    require(0.75 < loss / a["gain"]["etas_minus_B3"]["value"] < 1, "nearly the gain over B3")
    b3 = a["gain"]["etas_minus_B3"]
    half = (b3["high"] - b3["low"]) / 2 * np.sqrt(a["days"] / load("power")["days"])
    require(half > 3 * b3["value"], "the gain over B3 is far below what 106 days can show")
    put("halfShort", num(half, 2))
    put("planted", len(planted))
    tests = load("tests")["tests"]
    put("tests", tests)
    headline(a, late)
    tail(c)
    lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (HERE / "results.tex").write_text("% written by paper/make.py\n" + "\n".join(lines) + "\n")
    readme(tests)


if __name__ == "__main__":
    main()
