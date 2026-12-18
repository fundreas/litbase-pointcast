# Forecast freeze, history and accuracy

How a matchday's forecast is produced, when it stops changing, and how it is
scored afterwards. Code: `src/kickbase_xp/forecasts.py`, `accuracy.py`,
`publish.py`; schedule: `.github/workflows/forecast.yml`.

## Schedule

| Run | Purpose |
|---|---|
| 22:20 UTC, every day | follows Kickbase's market-value update (~22:00 CET) |
| 14:30 Europe/Berlin | an hour before a Saturday 15:30 kickoff |
| 17:30 Europe/Berlin | an hour before a Tuesday 18:30 kickoff |
| 19:30 Europe/Berlin | an hour before a Friday 20:30 kickoff |

The three Berlin-time runs happen every day, not only on matchdays. GitHub may
start a scheduled job late; the hour is the margin.

Cron is UTC. Both the summer (UTC+2) and winter (UTC+1) equivalents are
scheduled, and the workflow's `gate` job drops the set that does not match
Berlin's current UTC offset. It compares the cron line that fired
(`github.event.schedule`) with `TZ=Europe/Berlin date +%z`, so a job that
starts late is still judged by the slot it was scheduled for.

## The rule

1. **First kickoff.** A matchday's `firstKickoff` is the earliest kickoff of
   any of its matches.
2. **Started.** A matchday is started once `firstKickoff <= now`, where `now`
   is read once, when the run begins (`kickbase-xp publish` starts; for
   `kickbase-xp run`, before the fetch).
3. **Before the start**, every run trains and overwrites
   `data/forecasts/{seasonId}/{matchday}.json`.
4. **After the start**, no run trains for that matchday. The stored file is
   published unchanged, byte for byte, for every player, including those
   whose own match has not kicked off.
5. **A run that straddles the kickoff** (began before it, finished training
   after it) does not replace the stored file. The clock is read a second
   time right before the write for this; the run then publishes the stored
   forecast. So the frozen forecast is always one that was complete before
   kickoff.
6. **Current matchday.** `current.json` points at the lowest matchday that
   still has a match to kick off. It stays on the running matchday, frozen,
   until its last match has started, then moves to the next one, which is
   forecast again on every run.
7. **Explicit `--matchday`.** For a matchday that has not started it behaves
   like any run. For a started one it republishes the frozen file. Only with
   `--overwrite-frozen` is the file replaced, by a reconstruction (below).
8. **Nothing stored for a started matchday** (a run missed the kickoff
   entirely, or the store is new): the run reconstructs it once, so the site
   always has a current matchday. The result is marked `backfilled`.

While a matchday is running, every run still fetches and publishes snapshots,
events and rankings.

## What is stored

One JSON file per matchday, committed by the workflow:

```
data/forecasts/{seasonId}/{matchday}.json
{
  "seasonId", "matchday", "generatedAt", "firstKickoff", "backfilled",
  "predictor", "model", "topFeatures", "recentValidation",
  "players":  [...],                    // as in /v1/matchday/{md}.json
  "features": {playerId: {...}},        // the digest in /v1/players/{id}.json
  "lineups":  {"index": {...}, "teams": [...]}   // /v1/lineups/ files
}
```

`frozen` is not stored: it is derived from `firstKickoff` when the site is
built, which is what lets the file stay byte-identical after kickoff.

## What is published from it

| Path | Source |
|---|---|
| `/v1/matchday/{md}.json` | every stored matchday of the season |
| `/v1/lineups/{md}/{teamId}.json` | every stored matchday of the season |
| `/v1/matchday/current.json`, `/v1/lineups/current/`, `/v1/lineups/index.json`, `/v1/players/` | the current matchday's file |
| `/v1/index.json` → `matchdays` | `{matchday, frozen, firstKickoff, backfilled, generatedAt}` per stored matchday |

New fields on the matchday payload: `frozen`, `firstKickoff`, `backfilled`.
`generatedAt` there (and on every player entry and lineup file) is when the
run that produced the numbers began. `/v1/index.json` gains `matchdays`,
`frozen` and `forecastGeneratedAt`; its own `generatedAt` is the site build.
Nothing existing was renamed or removed.

## Reconstruction (`backfilled: true`)

`kickbase-xp backfill-forecasts` recreates the forecast of every started
matchday that has no file, or only a reconstructed one:

- the model's `now` is one minute before `firstKickoff`, so nothing from that
  matchday or later is known to the features or the training set;
- player status and market value come from the last daily snapshot dated
  before the kickoff day (at most seven days back). The kickoff day's own
  snapshot is written at 22:20 UTC, which on a Friday is after kickoff;
- `generatedAt` is when the reconstruction ran.

Limits: before 2026-09-10 there is no snapshot, so status is `unknown`
(treated as fit) and `marketValue` is null for matchdays 1 and 2 of 2026/27;
players who have left the league since are missing; the squad list is today's.

It is a manual command (or the `forecast_backfill` input of the workflow),
never part of a scheduled run, and safe to re-run: forecasts that were really
served are kept unless `--overwrite-frozen` is passed.

## Accuracy

Published for a matchday once its forecast is frozen and its events are
`final` (`/v1/events`, 30 hours after the last kickoff).

- **Actual points** are read from the table behind `/v1/rankings/matchday`,
  so they agree with it. A forecast player without a row there took no part:
  `actual: 0`, `played: false`.
- `played` and `started` follow the performance feed's lineup label (started,
  came on), with minutes as the fallback, as the model's own labels do.
- `error = actual - xP`, using the published `xP` (one decimal).
- A summary is `{count, mae, bias, coverage}`: mean absolute error, mean
  error, and the share of actuals with `p20 <= actual <= p80` among rows that
  have both quantiles. Each is given twice: `all` and `played`.
- `/v1/accuracy/matchday/{md}.json`: `summary`, `byPosition`, `byTeam`
  (team id as in the forecast), `players`.
- `/v1/accuracy/index.json`: `summary` pooled over all listed matchdays,
  `matchdays` (one summary pair each, with `backfilled`), `players`
  (`{playerId, matchdays, mae, bias}`).

The schemas are in `/v1/openapi.json` (`MatchdayAccuracy`, `AccuracyIndex`).
