# quake-prices

How well can the largest earthquake of the next day be forecast, worldwide, and what does that mean for the price
of a contract on it?

**Question.** Daily contracts and catastrophe bonds pay when the largest magnitude of a period reaches a strike. Does the
standard statistical model of earthquake clusters give better chances for that than simple counting?

<!-- results: written by paper/make.py -->
**Answer.** A little better than counting, and not in the tail. On 3,897 test days (1 January 2016 to
1 September 2026), an earthquake-cascade model (ETAS) beats the main baseline, a Poisson process with the rate of the last year, by
0.022 in log score per day (95% interval 0.014 to 0.031). The rule was written before the test years were scored. To be read with it:

- Against the toughest of three baselines, the plain share of past days, the gain is about half: 0.011 (0.004 to 0.018).
- **From magnitude 6.4 up there is no clear advantage**, and over the share of past days it is clear at 5.6 and 5.8 only. At 5.2 and
  5.4 the forecasts are slightly too low.
- The scores use magnitudes as downloaded in December 2026. For 106 days the catalogue was rebuilt as it looked at the time. Of the events
  that were at 5.0 or more, 17% had moved by 0.2 or more since their first value. Forecasts moved by 0.006 on average at the most
  sensitive strike and by 0.06 at most, but the class of the day's largest event, read five hours after the day, was another one on 14 days.
- The magnitude law that won for the daily ladder must not be carried over to a catastrophe bond: it expects 26 events of M8.5 or more
  since 1973, where 6 were seen. In the example bond that error is larger than the whole published risk load.

121 tests. All 61 errors planted in the code are noticed; that list grew together with the tests.
<!-- end of results -->

![Gain of the ETAS model over three baselines, and by strike](paper/figures/headline.png)

The paper, [paper/quake-prices.pdf](paper/quake-prices.pdf), has the method, the checks and the limits. The evaluation rule and every
later change to it, with dates and reasons, are in [docs/evaluation-rule.md](docs/evaluation-rule.md).

## What is in it

| Part | File |
|---|---|
| Catalogue, cut in time in one place only | `catalog.py` |
| Magnitude laws fitted to rounded magnitudes | `magnitudes.py`, `completeness.py` |
| ETAS likelihood and exact gradient in linear time, fit, simulator, residuals | `etas.py`, `fit.py`, `simulate.py`, `residuals.py` |
| Chance of the largest magnitude, and the distribution of the number of events, from one integral equation | `forecast.py` |
| Daily forecasts, baselines, scores, bootstrap | `daily.py`, `score.py` |
| The catalogue as it was public at a past moment | `versions.py` |
| A parametric layer with a published risk load | `layers.py` |

All of these are in `src/quakeprices/`; the experiments are in `bench/` and their stored results in `results/`.

## Try it without any data

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv venv -p 3.12 && uv pip install -e ".[dev,bench]" && source .venv/bin/activate
pytest -q
python examples/one_day.py      # a simulated history, and the chances for its next day
```

## With real data

The catalogue is the public-domain [ComCat](https://earthquake.usgs.gov/fdsnws/event/1/) of the U.S. Geological Survey. It
changes after the fact, so a new download gives slightly different numbers, and `paper/make.py` then stops at sentences that no longer
hold. `python paper/make.py --numbers-only` writes the numbers all the same.

```sh
quakeprices fetch-comcat data/usgs --until 2026-12-17
quakeprices fetch-versions data/usgs --since 2026-08-25 --until 2026-12-17 --out data/versions   # one request per event
quakeprices verify data/usgs                # compares the files with their checksums
python bench/reproduce.py data              # every experiment, then the numbers of the paper
cd paper && latexmk -pdf quake-prices.tex
```

## What it does not show

- **No market price is used.** A comparison with prices is described in the evaluation rule and has not been run.
- The model has no space, no events below M5.0 and no correction for the events missing after great shocks.
- The catastrophe bond is an invented example with a worldwide trigger. Its risk load was fitted by others to bonds of 1999 to 2009.

## Licence

MIT, see [LICENSE](LICENSE). Catalogue data: U.S. Geological Survey, public domain.
