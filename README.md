# quake-prices

How well can the largest earthquake of the next day be forecast, worldwide, and how do the forecasts compare with the
prices of contracts on it?

**Question.** Daily contracts and catastrophe bonds pay when the largest magnitude of a period reaches a strike. Does the
standard statistical model of earthquake clusters give better chances for that than simple counting, and than the prices of a
traded daily ladder?

<!-- results: written by paper/make.py -->
**Answer.** A little better than counting, not in the tail, and not clearly better than market prices. On 3,897 test days (1 January 2016 to
1 September 2026), an earthquake-cascade model (ETAS) beats the main baseline, a Poisson process with the rate of the last year, by
0.022 in log score per day (95% interval 0.014 to 0.031). The rule was written before the test years were scored. To be read with it:

- Against the toughest of three baselines, the plain share of past days, the gain is about half: 0.011 (0.004 to 0.018).
- **From magnitude 6.4 up there is no clear advantage**, and over the share of past days it is clear at 5.6 and 5.8 only. At 5.2 and
  5.4 the forecasts are slightly too low.
- The scores use magnitudes as downloaded in December 2026. For 106 days the catalogue was rebuilt as it looked at the time. Of the events
  that were at 5.0 or more, 17% had moved by 0.2 or more since their first value. Forecasts moved by 0.006 on average at the most
  sensitive strike and by 0.06 at most, but the class of the day's largest event, read five hours after the day, was another one on 14 days.
- **Against market prices** (a daily ladder on Kalshi, 106 days from 2 September 2026 to 16 December 2026, rule fixed before any price was compared): the
  model's log score beats that of the mid by 0.14 per day, but the 95% interval (−0.02 to 0.32) includes zero, so it is not called better;
  counting past days does about as well (0.13). Mids lie above the model by 0.036 per strike (0.025 to 0.048), most at high strikes,
  but on average the model lies between bid and ask at every strike but one, and the gap is smaller than half the spread (0.061):
  read from the quotes, neither a longshot bias nor a tail premium is supported. Buying one contract at the ask, or No at one minus the bid, when the edge after
  the fee exceeds $0.02 made $1.16 over 185 trades, $0.011 per day (−0.14 to 0.17). Secondary runs later in the day
  earn $0.10 to $0.14 per day; they are not claimed. For series this short, bootstrap intervals said to be 95% cover only
  77% to 92% of the time.
- The magnitude law that won for the daily ladder must not be carried over to a catastrophe bond: it expects 26 events of M8.5 or more
  since 1973, where 6 were seen. In the example bond that error is larger than the whole published risk load.

144 tests. All 86 errors planted in the code are noticed; that list grew together with the tests.
<!-- end of results -->

![Gain of the ETAS model over three baselines, and by strike](paper/figures/headline.png)

![Prices against forecasts by strike, the summed log score of the model minus the mid, and the summed profit of the trading rule](paper/figures/part-b.png)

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
| Forecasts at a moment of the day, with events known an hour before | `intraday.py` |
| Stored quotes and settlements, the taker fee in whole cents, the trading rule | `market.py` |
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
quakeprices fetch-kalshi data/kalshi --day 2026-12-17   # the folder name the scripts expect for the listings
quakeprices verify data/usgs                # compares the files with their checksums
python bench/reproduce.py data              # every experiment, then the numbers of the paper
cd paper && latexmk -pdf quake-prices.tex
```

## What it does not show

- **Few days of prices, one venue.** The comparison with prices covers a few months of one exchange's daily ladder, hourly quotes
  without depth, and one contract per trade. It says nothing about how much could be traded, and in so few days a "no difference"
  does not mean that prices are fair.
- **The market data are not in this repository.** They come from Kalshi's public API. Its developer agreement asks for written
  permission to store or share API data other than for a member's own trading; none was obtained, and the comparison was run on
  a decision recorded in the evaluation rule. Only the fetch code, derived results and a small sample (mid, spread, volume and outcome per strike of the monthly and yearly ladders, at one moment each) are
  published; a reproduction needs its own download.
- The model has no space, no events below M5.0 and no correction for the events missing after great shocks.
- The catastrophe bond is an invented example with a worldwide trigger. Its risk load was fitted by others to bonds of 1999 to 2009.

## Licence

MIT, see [LICENSE](LICENSE). Catalogue data: U.S. Geological Survey, public domain.
