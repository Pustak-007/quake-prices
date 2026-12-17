# The contract, read word by word

Read on 2026-12-18 (Hong Kong time) from three sources, all stored with the raw data:
the exchange's terms `BIGGESTQUAKE.pdf` (file dated 1 December 2026), its product certification of
11 June 2025, and the fields `rules_primary`, `rules_secondary` and the expiry times of each market
from the public API. The terms say that the API texts and links "are not part of the binding Terms".

## What pays

A daily market with strike *m* pays $1 if the highest magnitude that the USGS reports for an
earthquake with origin time in that UTC day is *m* **or higher**. There are ten strikes a day, from 5.2
to 7.0 in steps of 0.2. Monthly and yearly markets have the same form with higher strikes.

| Question | Answer | Consequence for a model |
|---|---|---|
| Which day? | 00:00:00 to 23:59:59 UTC, by origin time, both ends included | Daily forecast windows are UTC days |
| At or above? | "or higher" | A 6.0 pays the 6.0 strike |
| Which magnitude? | The primary magnitude in the event's page header, of any type | mb for most small events, Mw for large ones; no conversion |
| Rounding? | "To the precision displayed by USGS (typically one decimal place)" | An event of 5.95 shows as 6.0. Strike *m* means a true value from *m* - 0.05 |
| Automatic solutions? | Count, like reviewed ones (stated since 2 December) | Early values matter, not only final ones |
| Later revisions? | Ignored after the cutoff. Events deleted before it do not count | Today's catalogue is not exactly what settled the market |
| When does trading stop? | At the end of the UTC day | No trading between the day and the reading of the catalogue |
| Early end? | A strike can resolve Yes during the day once a *reviewed* event reaches it | Quotes of a resolved strike stop: missing quotes are informative |
| Which events? | Anything in ComCat worldwide | Non-tectonic events are "earthquakes" only if USGS types them so |

## The cutoff changed twice

The magnitude that counts is the one shown at a certain moment. That moment is not the same for all days:

| Days (UTC) | Listed expected expiry | Wording |
|---|---|---|
| 2 September to 10 November 2026 | 23:59 the same day | "magnitude displayed at Expiration, preferentially moment magnitude (Mw) and otherwise the primary magnitude type" |
| 11 November to 1 December 2026 | 15:00 the next day (10:00 in New York) | the same |
| from 2 December 2026 | 05:00 the next day (midnight in New York) | "highest primary magnitude shown in a USGS event header", "regardless of magnitude type" |

So the preference for Mw was dropped on 2 December, and "at Expiration" was not one fixed time before.
The study uses the exchange's own settlements as outcomes and compares them with the catalogue, rather
than rebuilding settlements from today's magnitudes.

## Open points

- The listed expiry is an expected time. The API also gives the time of settlement, which is not read
  before the evaluation because it can reveal the result.
- One strike of the yearly market of 2025 is listed as 8.199999. Daily strikes have no such values.
