# Evaluation rule

Written and committed on 2026-12-18, before any score was computed on the test years or on market
prices. Changes after that are listed at the end with their date and reason. Nothing above the line
"Changes" may be edited silently.

## Periods

| Name | Days (UTC) | Use |
|---|---|---|
| History | from 1973-01-01 | Events excite later ones; not scored |
| Choice years | 2011-01-01 to 2015-12-31 | Choose between the variants below, models fitted to 2010 |
| **Test** | 2016-01-01 to 2026-09-01 | Part A: forecasts against the catalogue |
| **Market** | 2026-09-02 to 2026-12-16, 106 days | Part B: forecasts against prices |

`src/quakeprices/periods.py` holds the dates. Days after 16 December may be added to the market period
later. They are then reported as a separate line, and the result for the 106 days stays in the text.

## What had been seen when this was written

- Training years: everything in `results/catalog.json` and `results/fit.json`.
- Test years: the total number of rows of the download (295,556 from 1973 on). One search for a broken row
  printed 16 events from 2016 to 2026, the largest of M6.7 and M6.2.
- Market period: 7 events of 16 and 17 December 2026 (M4.5 to 5.1), the quotes of the daily ladder of 17
  December, and the first hourly candle of strike 6.0 for 1 October and 1 December, all while testing the
  download. 17 December is not in the market period for this reason. No settlement result, last price or
  settlement time of the market period was displayed, but they are in the stored files. Total volume,
  strikes, rule texts and expected expiry times were read.

## Model

Temporal ETAS at M5.0 and above (`etas.py`), because the lowest strike is 5.2. Variants and choice:

- **Start of the fit**: 1975, 1980, 1990, 2000 or 2005.
- **Magnitude law**: plain, tapered or empirical (`magnitudes.py`), fitted from one of the same five years.

That is 5 and 15 variants. Each is fitted up to 2010 and scored once on the choice years: the start by the
log-likelihood of the event times, the law by that of the magnitudes. `bench/fit_report.py` takes the best of each
(`chosen` in `results/fit.json`): **start 2000, and the empirical law from 2005**. The best and worst start
differ by 0.006 per event, so another choice should change little; the other starts are reported as a
check. "Gain over the variant's own Poisson rate" is in the same file but does not rank variants, because
each has a different opponent.

Known weakness of the chosen model: no background is left (mu = 0) and p is just below 1, so the long memory
of old events does the work of a background that changes with detection. `bench/recovery.py` shows that
steps of 25% in the background are enough to produce this. The rescaled waits have the
right distribution, but neighbouring ones are slightly correlated (0.035, far more than chance) and the long-run
count drifts out of its 95% band. It is used as a short-term forecaster, not as a description of the Earth.

Parameters are refitted each 1 January on all events before that day, with the same start and law. No event
after the moment of the forecast is used. A frozen fit (data to 2015) is reported beside it.

## Part A: against the catalogue

At 00:00 UTC of each test day, forecast the distribution of the day's largest magnitude over eleven
classes: below 5.2, the nine steps of 0.2 up to 7.0, and 7.0 or more. The outcome comes from the
catalogue as downloaded.

Baselines:
- **B1** Poisson with the rate of the same fit window, same magnitude law.
- **B2** Poisson with the rate of the last 365 days, same law. **This is the main opponent**: it adapts to changes
  in detection, which B1 does not.
- **B3** The share of days per class in the last 3,650 days before the year of the forecast.

Primary number: mean log score of ETAS minus B2, per day, with a 95% interval from a stationary
bootstrap of days with mean block 30 days (10,000 draws, fixed seed). ETAS is called better only if the
interval excludes zero. Secondary, without claims of significance: the same against B1 and B3, the Brier score
per strike, a reliability table per strike, the count of M5+ per year against its forecast (N-test),
the number of days at each strike, and the result by year.

Known leak: magnitudes are those of the download, not those known on the day. It affects all
forecasters alike in Part A through the outcome, and ETAS a little more through its history.

## Part B: against prices

Unit: a UTC day. Moment of the main comparison: **00:00 UTC**, the start of the day. Secondary: 06:00, 12:00 and
18:00, where the model also knows the day's events so far.

- The price is the mid of the closing bid and ask of the hourly candle that ends at that moment. A strike
  counts if both sides are quoted (bid at least $0.01, ask at most $0.99, bid below ask). Mids are not
  forced to fall with the strike; how often they do not is reported. Strikes left out are counted.
- The model uses only events with an origin time at least one hour before the moment. If the USGS product history gives the
  magnitude known at that moment, that value is used, otherwise the download's, and both are reported.
- Outcomes are the exchange's settlements. Days where today's catalogue disagrees are listed.

Numbers, at 00:00 UTC:
1. **Primary: score.** Sum over counted strikes of the log score of the model minus that of the mid, mean per
   day. Interval: bootstrap of days with mean block 7 days, 10,000 draws.
2. **Gap.** Mean of mid minus model per strike, with the same bootstrap. It is called an implied risk premium only with
   the remark that it cannot be told apart from an error of the model in 106 days.
3. **Executable profit.** Buy one Yes at the ask if model minus ask minus fee is more than $0.02; buy one No at one minus the bid
   by the same rule; hold to settlement; pay the taker fee of the exchange's schedule. The series has
   `fee_type` "quadratic" and multiplier 1. The schedule itself could not be read on 2026-12-18 (the site refuses
   scripts), so its formula has to be read and recorded here before any profit is computed. Reported per
   day with the bootstrap, and by strike. Variants: margins of $0.00 and $0.05, and the quotes one hour later. Hourly
   candles have no depth, so this is for one contract and says nothing about capacity.

Monthly and yearly ladders are three events. They are described, not tested.

## What 106 days can show

From `bench/power.py`, with the days of 2005 to 2015 in place of market days (80% power, 5% level): the
average price of a strike must differ from the true frequency by the gaps in `results/power.json`, between
about $0.05 at strike 7.0 and $0.20 at strike 5.6, to be noticed. For the whole ladder, a forecaster whose odds are
wrong by a constant factor is told apart from the right one only if the factor is about 3.9 (too high) or
1/4.9 (too low). **So a result of "no difference" in Part B will not mean that prices are right**, and the text has to say so.

## Number of comparisons

One primary number per part. All others are secondary and reported in full, whatever they show.

## Changes

- 2026-12-18, before any score: an hour without a candle is an hour in which the quote did not change. In
  `results/download.json` the first quote after such an hour always equals the last one before it, and no minute
  candle falls inside one. So "the hourly candle that ends at that moment" means the last one that ended by
  then.
- 2026-12-18, before any score: details of Part A that were left open.
  - The test days are 2016-01-01 to 2026-09-01, both included. Events of M5.0 or more from 1973 on excite.
  - B1 uses the events per day from 2000 to the 1 January of the refit, B2 those of the 365 days before the forecast.
  - The bootstrap wraps around the end of the period, and the interval is the 2.5% to 97.5% range of the resampled
    means. Its coverage on simulated dependent series is reported with it.
  - Reliability tables have the edges 0, 0.02, 0.05, 0.1, 0.2, 0.3, ..., 0.9, 1.
  - N-test: the yearly count is compared with its exact distribution under the daily forecasts, not with a Poisson law,
    which would be too narrow because aftershocks come in groups.
- 2026-12-18, before any score: the code is first run on the choice years with models fitted to 2010, to find errors. The
  choice of the model does not change after it.
- 2026-12-18, before any price was compared: the fee. Read in a browser on the exchange's site: its fee schedule
  (PDF of 7 July 2026, table of general trading fees) and its fee page, where no change was announced and the daily series is
  not among the exceptions. The page with the formula did not render. 0.07 x contracts x P x (1 - P), rounded up to a
  cent, gives all 15 rows of the table that were read, for 1 and for 100 contracts; 0.069 and 0.071 do not. For one contract
  that is $0.01 or $0.02.
- 2026-12-18: seen since this rule was written, all in the market period: one event of 2 September (M6.2), while testing
  the download of earlier magnitudes; that strike 5.6 of 17 October closed early, so it paid; and how long markets were
  open, without their names.
- 2026-12-18, before any price was compared: **Part B is on hold.** The exchange's developer agreement (v1.1), read after the
  download, binds every user of the API, limits its use to a member's own trading, and forbids storing the data for other
  purposes or sharing it without written permission. No price, quote or settlement has been evaluated.
- 2026-12-18, before any difference between versions was computed: **how much the known leak matters** (`bench/revisions.py`,
  stored versions of the 2,534 events of M4.5 or more from 25 August to 16 December 2026). No price is used. Seen
  before: the structure of the files, all versions of one event (M4.8), and the eight rows of deleted events. That the rule below gives
  the catalogue's magnitude for all 2,534 events when applied to all versions was checked while it was written.
  - Magnitude public at a moment: among the origin products indexed by then, take the last version of each source and code, drop
    deleted ones, and use the one with the largest preferred weight. The time is `indexTime`, when the catalogue got the product, not
    `updateTime`, when the sender made it; the difference is reported.
  - Events: delay from origin time to first publication (median, 90%, 99%, largest; by final magnitude below and from 5.5). Final minus
    first public magnitude in tenths: its whole distribution, for events of M5.0 or more at any time, and separately for
    those before 1 October, because later ones may still be revised. How many crossed 5.0, in each direction.
  - Days 2 September to 16 December, 106 days: the class of the day's largest magnitude as public at 00:00, 05:00 and 15:00 after
    the day, against the download; number of days that differ, and number of strikes decided differently.
  - Forecasts at 00:00 UTC of the same days with the model of 1 January 2026. Three histories: the download (as in Part A); the download
    without events not yet public; the events and magnitudes public at that moment. Per strike: mean, mean absolute and largest
    difference of the chance. Mean difference of the daily log score against the download's outcome, with the bootstrap of Part
    B (blocks of 7 days). The model itself is not refitted with early magnitudes, and events before 25 August keep their later ones.
  - Deleted events without a twin (another event within 100 s and 1,000 km) count as public from their origin time, which is the
    worst case, until their last update. Events that were 5.0 or more and are below 4.5 now cannot be seen in these files.
  - Whatever comes out, Part A is not changed.
- 2026-12-18: the cat-bond section prices an invented contract, so it has no score. Its trigger levels and term are fixed here before any
  value is computed: a three-year bond that loses its principal in a straight line from M8.5 (attachment) to M9.0 (exhaustion)
  by the largest magnitude anywhere, and one-year digital layers at 7.5, 8.0, 8.5 and 9.0. The Wang parameter is taken
  from a published fit to cat bonds, with the spread between published values shown as a range.
- 2026-12-18, before any value of the cat-bond section was computed: its details. Loss of principal 0 at 8.5, then 20% for each 0.1 up to
  100% at 9.0, by the magnitude shown with one decimal. Wang parameters from Galeotti, Guertler and Winkelvos (working paper IF29V4,
  version of 13 October 2011), who fit spreads of cat bonds issued from 1999 on. Main: Student-t version of Table 1, lambda 0.471 with 7 degrees of
  freedom. Range: the other three fits, {0.499, 8} of Table 2 and the normal version with 0.673 and 0.648. The transform
  is applied to the chance of each year. Three magnitude laws (plain, tapered, empirical) and two starting days (17 December 2026, and
  the day after the largest event of the test years) show how much the physical chance itself is uncertain. The plain Poisson rate and
  the count of such events since 1973 are given beside it.
- 2026-12-18, **after** the first run of `bench/revisions.py`: two things were added to its output, none removed. (1) The outcomes are also counted
  without deleted events, to see the part of one false report of M7.0 (24 October,
  stored under two codes, removed after 2.5 days): it decides one strike. (2) 714 events were first indexed more than a day after they happened, which could also mean that the service
  dropped their early versions. Their serial codes show when they were created.
- 2026-12-18, **after** the first run of `bench/cat_bond.py`: the empirical law, chosen on days whose ladder ends at 7.0, gives a chance of
  39% a year for M8.5 or more, while the catalogue has six such events in 54 years. A check of each law's tail against the counts since
  1973 was added, and the digital layers are given for all three laws. The terms of the bond, the laws and the loads
  stay as they were fixed. The daily ladder ends in one class "7.0 or more", so Part A does not depend on the tail above it.
- 2026-12-18, **after** a review of the finished draft: checks added with all results known (`bench/after_review.py`). Brier scores by strike and the gain
  by recent shocks against B3 as well, because B3 is the stronger opponent; the five start years of the fit scored on the test years, which "Model" above
  promised and Part A had left out; other windows for counting past days; the coverage of the yearly count ranges in simulated years. For the bond: a row from the bare
  counts since 1973, and a Poisson process with the model's own mean count. The range called "exact" above adds one-day-ahead distributions as if independent. No choice and no
  number of Part A changed.
- 2026-12-18, before any price was compared: **Part B runs.** The owner decided to use the stored market data and to
  publish results derived from it, after being told that the exchange's developer agreement does not allow this use without
  written permission. No permission has been asked for or given. No raw market data is redistributed: the repository holds the
  fetch code, counts and derived results only. No new download was made for Part B.
- 2026-12-18, before any price was compared: the fee table. Its text was extracted from the exchange's fee schedule (PDF "last
  updated and effective: July 7, 2026") in a browser. The general trading fee table has 21 rows, not 15: prices $0.01, $0.05,
  $0.10, ..., $0.95, $0.99, each with the fee for 1 and for 100 contracts. The earlier reading had seen only part of it. The formula
  above is tested against all 21 rows (`tests/test_market.py`).
- 2026-12-18, before any price was compared: seen while writing this entry, from the listings only: all 1,060 daily markets of the
  106 days are finalized, ten strikes a day (5.2 to 7.0); markets opened 3 to 4 hours before their day, except one day whose ten
  opened 1 hour after its start; listed expected expiries 24, 29 or 39 hours after the start of the day. The monthly and yearly
  events are November 2026 (finalized), December 2026 and the year 2027 (both open), with their strikes and opening times. An
  eight-strike yearly event of 2025 listed under the daily series is outside the rule and is left out. Field names of listings
  and candles, and that candle quotes are strings in dollars with four decimals in both schemas.
- 2026-12-18, before any price was compared: **details of Part B that were left open.**
  - Days: the 106 days 2026-09-02 to 2026-12-16, one daily event each. Units of score: natural logs.
  - Quote at a moment: the last hourly candle with an end at or before the moment, of a market that opened before the moment
    and had not closed by it (`close_time` after the moment). Close of `yes_bid` and `yes_ask`, from `close_dollars` or `close`.
    A strike without such a candle, or whose market was closed, or not quoted on both sides, is left out and counted by reason.
  - Outcome: the field `result` ("yes" or "no"); it must agree with `settlement_value_dollars` (1 or 0). Any other value leaves
    the strike out and is listed. Settlement against the catalogue: the strikes where today's download says otherwise are listed,
    and also those where the magnitudes public at the listed expected expiry (`versions.py`, as in `bench/revisions.py`) say otherwise.
  - Model: the fit of 1 January 2026 (all events before it, start 2000, empirical law from 2005), as the yearly refit of Part A
    prescribes. Moment t, cut t - 1 hour. Events with an origin before the cut enter, with the magnitude public at t where stored
    versions exist (events from 25 August 2026, deleted events without a twin as in `bench/revisions.py`), the download's otherwise.
    The forecast window is from the later of the cut and the day's start to the day's end. At 00:00 the hour before the cut and
    the moment holds no known event and is treated as empty (a small error that can only lower the chance). At 06, 12 and 18 the
    window starts at the cut, so the unknown hour inside the day is forecast, and the largest known event of the day before the
    cut is added: a strike it has already reached is left out (the model's chance would be exactly 1) and counted, with its
    settlement.
  - Variants of the model, reported beside the primary, not instead of it: the download's magnitudes and events (as Part A); and
    no cut (all events before t).
  - Score: per day, the sum over counted strikes of log(model) minus log(mid), with log(1 - .) for a strike that settled No.
    A day without a counted strike is left out of the mean and counted. Also reported: the same per strike (mean over the days on
    which it counts), and the plain baselines B2 and B3 of Part A in place of the model (secondary: does any simple forecast beat
    the mid?).
  - Gap: per strike, the mean of mid minus model over the days it counts; resampling days and dividing the resampled sum by the
    resampled count. Also pooled over strikes.
  - Profit: at most one contract per strike and moment, Yes at the ask if model - ask - fee > margin, else No at 1 - bid if
    (1 - model) - (1 - bid) - fee > margin. Fee in whole cents, rounded up exactly with integers. Payoff $1 to the winning side at
    settlement, no other fee. The daily profit is the sum over strikes, 0 on a day without a trade; the mean is over all 106 days.
    Reported: mean per day with the bootstrap, number of trades, Yes and No apart, by strike (trades, mean and sum). The variant
    "quotes one hour later" keeps the forecast made at 00:00 and decides and trades at the quotes of 01:00.
  - Secondary moments 06, 12 and 18: the three numbers by the same rules, without claims.
  - Bootstrap: days, mean block 7, 10,000 draws, seed 0, wrapping, 2.5% to 97.5%. Its coverage for 106 days was found too
    narrow (`results/bootstrap_coverage.json`); this is stated with every interval of Part B.
  - Also counted: mids that rise from one counted strike to the next one up (pairs and days); median spread per strike.
  - Monthly and yearly events, described only: for each strike, the mid at the first 00:00 UTC after the market opened, and the
    model's chance with each of the three magnitude laws of `bench/cat_bond.py` for the rest of the window (for the year 2027:
    365 days from that moment, which is not the same window; said where it is shown), adding events already known in the window;
    the settlement where there is one.
- 2026-12-18, before any price was compared: `bench/part_b.py` was first run with invented quotes and settlements (`dry`), to find
  errors in the code. The real listings' opening and closing times were used in it, so the names of the reasons for leaving a strike
  out at 00:00 and 01:00 were seen, not their counts. 25 errors were planted in the new code; two got through at first (an event
  exactly at a strike, the length of the window) and tests were added before the run.
- 2026-12-18, **after** the run of Part B (16:17 HKT): one technical error in a count of the data checks. "Markets closed before the
  end of their day" compared seconds, and 695 of the 1,060 markets close at 23:59:59, so it counted all of them. It now counts
  markets closed a minute or more before the end of their day. The script was run a second time for this; every other number of
  `results/part_b.json` is the same in both runs (compared with `diff`). No choice was changed.
- 2026-12-18, **after** the run and after a review by a reader who had not seen the results (third run): outputs were added and no
  choice was changed. Added to `results/part_b.json`: mean bid and mean ask per strike, the share of days on which the model lies
  between bid and ask, mean half spread; how much of the summed score falls on the best ten days in a row; a variant that counts
  each deleted event without a twin once (the false M7.0 of 24 October was stored under two codes and, by the rule, counted
  twice); for strikes left out for want of a bid, how they settled. A recursive comparison of the second and third outputs found
  no earlier number changed or missing. The primary numbers stay those of the rule; the added ones are labelled after the fact.
