# kickbase-xp

Expected Kickbase points (`xP`) for every Bundesliga player, for the next
matchday, rebuilt four times a day on free GitHub infrastructure and published
as static JSON on GitHub Pages — a free, open expected-points API for Kickbase.
Each matchday's forecast is frozen at its first kickoff, kept, and scored
against the actual points.

Everything is derived from the Kickbase v4 API alone. No betting odds, no xG
feed, no LigaInsider scrape.

```
xP = P(plays) × E[points | plays]
```

## The published API

Versioned under `/v1/` from the first run, so a later schema change becomes
`/v2/` rather than a silent breakage for consumers.

| Path | Contents |
|---|---|
| `/v1/openapi.json` | OpenAPI 3.1 description of everything below |
| `/v1/index.json` | matchday, model metadata, recent validation, and `matchdays`: every published matchday with its `frozen` state |
| `/v1/matchday/current.json` | all players, sorted by xP |
| `/v1/matchday/{md}.json` | any matchday of the season; past ones as frozen at their first kickoff |
| `/v1/players/index.json` | compact player list |
| `/v1/players/{playerId}.json` | one player, including a feature digest |
| `/v1/lineups/index.json` | teams with an expected lineup for the next matchday |
| `/v1/lineups/current/{teamId}.json` | one team's expected XI, bench and absentees |
| `/v1/lineups/{md}/{teamId}.json` | the same, by matchday number, past matchdays included |
| `/v1/events/index.json` | finished matchdays with per-player match events |
| `/v1/events/matchday/{md}.json` | what every player on the pitch was credited with |
| `/v1/accuracy/index.json` | season to date: frozen forecast vs. actual points |
| `/v1/accuracy/matchday/{md}.json` | one final matchday: forecast, actual points and error per player |

```json
{
  "playerId": "1685",
  "name": "Joshua Kimmich",
  "teamId": "2",
  "position": "MID",
  "matchday": 3,
  "xP": 230.9,
  "p20": 103.9,
  "p80": 274.7,
  "pStart": 0.64,
  "status": "fit",
  "generatedAt": "2026-09-10T21:04:00Z"
}
```

The OpenAPI document is generated from the same constants as the output, and
the tests validate every published file against it, with unknown fields
rejected, so the two cannot drift apart. The spec itself allows unknown fields,
because v1 only ever grows by adding fields and a client validating against it
should not break when that happens. Its first `servers` entry is the deployed
Pages URL, which the scheduled job takes from `actions/configure-pages`. The
landing page links the spec as `rel="service-desc"` (RFC 8631).

`pStart` is P(in the starting XI), `pPlay` P(plays at all) and `pSquad`
P(in the matchday squad), each capped by the player's status; the `…Raw`
fields are the model's values before that cap. `pStart ≤ pPlay ≤ pSquad`
always holds.

`p20`/`p80` are **unconditional** — they already fold in the chance of not
playing at all, so a rotation risk shows up as a floor of `0` rather than as
an optimistic conditional number. That is the difference between a gamble and
a safe pick, which is what you actually want when setting a lineup.

Kickbase points run roughly −100…600 per matchday. An xP of 140 is a good
performance, not a typo.

### Freeze at first kickoff

A matchday is **started** once the earliest kickoff of any of its matches has
passed. From then on no forecast figure for it is recalculated, for any
player, including one whose own match is two days away. What stays published
is the last forecast from a run that began before that kickoff: the numbers a
manager could actually have set a lineup by.

```json
{
  "apiVersion": "v1", "seasonId": "42", "matchday": 14,
  "generatedAt": "2026-12-18T18:31:07Z",
  "frozen": true, "firstKickoff": "2026-12-18T19:30:00Z", "backfilled": false,
  "predictor": "two_stage_lgbm", "count": 475, "players": [...]
}
```

- `generatedAt` is when the run that produced the numbers began. It stops
  moving at the freeze. (`generatedAt` in `/v1/index.json`, the rankings, the
  events and the accuracy files is when the site was last rebuilt;
  `/v1/index.json` has the forecast's as `forecastGeneratedAt`.)
- `frozen` is `firstKickoff <= ` the start of the run that built the site.
- `backfilled: true` marks a forecast that was not served at the time but
  recreated afterwards (see [Automation](#6-automation--githubworkflowsforecastyml)).
- The freeze covers `/v1/matchday/{md}.json`, the lineups under
  `/v1/lineups/{md}/`, and, while that matchday is the current one,
  `/v1/lineups/current/`, `/v1/lineups/index.json` and the per-player files.
- `current.json` keeps pointing at the running matchday until its last match
  has kicked off, then moves on to the next one.
- Every stored matchday of the season stays published and is listed in
  `/v1/index.json`:

```json
"matchdays": [
  {"matchday": 13, "frozen": true, "firstKickoff": "2026-12-11T19:30:00Z",
   "backfilled": true, "generatedAt": "2026-12-18T16:20:11Z"},
  {"matchday": 14, "frozen": false, "firstKickoff": "2026-12-18T19:30:00Z",
   "backfilled": false, "generatedAt": "2026-12-18T16:31:07Z"}
]
```

The rule in full, with the edge cases, is in
[docs/forecast-freeze.md](docs/forecast-freeze.md).

### Accuracy

Frozen forecast against actual points. A matchday gets a file once its
forecast is frozen **and** its events are `final` (30 hours after the last
kickoff), so the actual points no longer change. They are taken from the same
table as `/v1/rankings`, so the two agree.

| Path | Contents |
|---|---|
| `/v1/accuracy/index.json` | season to date: overall summary, one row per matchday, one row per player |
| `/v1/accuracy/matchday/{md}.json` | every player of the frozen forecast, with summaries overall, by position and by team |

```json
{
  "apiVersion": "v1", "seasonId": "42", "matchday": 13,
  "generatedAt": "2026-12-18T22:24:10Z",
  "forecastGeneratedAt": "2026-12-11T18:31:02Z",
  "firstKickoff": "2026-12-11T19:30:00Z", "backfilled": false,
  "predictor": "two_stage_lgbm",
  "summary": {
    "all":    {"count": 475, "mae": 41.3, "bias": -2.1, "coverage": 0.71},
    "played": {"count": 281, "mae": 58.9, "bias": 6.4, "coverage": 0.58}
  },
  "byPosition": {"GK": {"all": {...}, "played": {...}}, "DEF": ..., "MID": ..., "FWD": ...},
  "byTeam": {"2": {"all": {...}, "played": {...}}, ...},
  "count": 475,
  "players": [
    {"playerId": "1685", "teamId": "2", "position": "MID",
     "xP": 230.9, "p20": 103.9, "p50": 221.0, "p80": 274.7,
     "pStart": 0.94, "pPlay": 0.97,
     "actual": 187, "played": true, "started": true, "error": -43.9}
  ]
}
```

(The figures above are illustrative.)

- `error = actual − xP`, from the published, rounded `xP`. `mae` is the mean
  of `|error|`, `bias` the mean of `error`: positive means the forecast was
  too low.
- `coverage` is the share of actuals inside `p20..p80`, bounds included, over
  the rows that have both. It is `null` when none does (the fallback predictor
  publishes no quantiles). A calibrated band would cover 0.6.
- `all` is every player in the forecast; one who took no part scored `0`.
  `played` is restricted to players who were on the pitch.
- A player who scored but was not in the forecast has no row.
- `/v1/accuracy/index.json` has the same `summary` pooled over all listed
  matchdays, `matchdays` (one `{matchday, backfilled, firstKickoff, all,
  played}` per matchday) and `players` (`{playerId, matchdays, mae, bias}`
  over every matchday the player had a forecast on, played or not).
- `backfilled` is carried over from the forecast: such a matchday measures
  what the model would have said, not what was served.

Per-manager accuracy is not published; a consumer computes it from these
files and its own league data.

### Rankings

Actual points of the running season, computed from the same performance
history the model trains on, so they cost no extra API calls.

| Path | Contents |
|---|---|
| `/v1/rankings/index.json` | ranked matchdays, each with `complete`, `matchesPlayed`, `matchesTotal` |
| `/v1/rankings/matchday/{md}.json` | points scored on matchday `md` alone |
| `/v1/rankings/season/{md}.json` | season totals over matchdays 1…`md` |
| `/v1/rankings/{matchday,season}/current.json` | the latest matchday that has kicked off |

Every file holds `overall` (top 100) and `byPosition` with `GK`, `DEF`,
`MID` and `FWD` (top 100 each). Ties share a rank (`1, 1, 3`), and a tie at
place 100 is kept whole, so a list can run a few entries long.

```json
{
  "rank": 1,
  "playerId": "1685",
  "name": "Kimmich",
  "teamId": "2",
  "teamName": "Bayern",
  "position": "MID",
  "points": 557,
  "minutes": 192,
  "appearances": 2,
  "pointsPerAppearance": 278.5
}
```

`appearances` and `pointsPerAppearance` exist in season files only. A
matchday entry lists the club the player played for that day; a season entry
lists the current club.

The ongoing matchday is ranked as it stands, with `complete: false` until
every match is three hours past kickoff. The cutoff is the last fetch, not
the wall clock, so a re-publish from stale history leaves out matchdays it has
no points for instead of presenting them as finished and empty.

### Lineups

The expected team sheet of every club for the predicted matchday, built from
the same probabilities as the matchday file.

```json
{
  "teamId": "2", "teamName": "Bayern", "opponentTeamId": "10", "isHome": true,
  "summary": {
    "formation": "4-4-2", "counts": {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2},
    "formationSource": "team", "usualFormation": "4-4-2",
    "formationHistory": ["4-4-2", "4-5-1"], "squadSize": 25, "confidence": 0.81,
    "tiers": {"sure": 8, "likely": 2, "coin_flip": 3, "bench": 9, "out": 3}
  },
  "lineup": {"GK": [...], "DEF": [...], "MID": [...], "FWD": [...]},
  "bench": [...],
  "out": [...]
}
```

Each player carries `pStart`, `pPlay`, `pSquad` (and their raw values), a
`tier`, a `depthRank` within his position and two rival links:

| Tier | Meaning |
|---|---|
| `sure` | in the expected XI, pStart ≥ 0.85 |
| `likely` | in the expected XI, pStart ≥ 0.60 |
| `coin_flip` | in the XI with a lower pStart, or outside it with pStart ≥ 0.35 |
| `bench` | expected in the squad, not in the XI |
| `out` | pPlay ≤ 0.05 or pSquad < 0.15 — status or model says he will not be there |

`replaces` on a bench player names the expected starter at his position he
would most likely replace (the one with the lowest pStart); `replacedBy` on a
starter names the next man up. Links never cross positions.

**Formations are in Kickbase positions.** Kickbase knows GK, DEF, MID and FWD
only, so `4-4-2` means four defenders, four midfielders and two forwards as
Kickbase classifies them, not a tactical system. The usual shape is the most
common one in the team's last five complete lineups of the *current* season
(earlier seasons are thinned by survivorship), falling back to the league's,
then to `4-4-2`. The XI is the shape within the team's observed range that
maximises summed pStart, with a penalty of 0.10 per player away from the
usual shape, so it only flexes on clear evidence and does not flap from night
to night.

### Events

What every player who was on the pitch was credited with on a finished
matchday: one file per matchday, so a season recap costs one request per
matchday instead of one per player per matchday.

| Path | Contents |
|---|---|
| `/v1/events/index.json` | matchdays with an events file, each with `final` and `players` |
| `/v1/events/matchday/{md}.json` | every player on the pitch, keyed by player id |

```json
{
  "apiVersion": "v1", "seasonId": "42", "matchday": 1, "final": true,
  "generatedAt": "2026-12-16T22:31:00Z", "eventFields": ["count", "points"],
  "count": 284,
  "players": {
    "237": {
      "teamId": "2", "matchId": "11914", "points": 145, "minutes": 95,
      "started": true, "cameOn": false, "leftAt": null,
      "events": {"4006": [2, 20], "4012": [12, 12], "4240": [18, -18], "4342": [1, 15], ...}
    }
  }
}
```

One matchday is ~285 players, ~93 KB (~10 KB gzipped as Pages serves it).
`events` maps each Kickbase event type id (`eti`, the ids of
`/v4/live/eventtypes`) to `[count, points]`. Ids, not names: the consumer
already holds the catalogue and classifies on its own, so the two cannot drift.
Two rules are applied first, the same ones the litbase app applies:

1. **Reversal pairs are dropped.** An entry whose `cei` names another entry,
   with points that sum to exactly zero, removes both. Each entry is in one
   pair at most, taken in creation order (`ei`): Kickbase sometimes awards,
   withdraws and re-awards the same action, and the re-award stays. The
   points left over always add up to the player's `points`.
2. **Zero-point entries are not counted.** They are structural (kick-off,
   started, on the bench, substituted) and only feed `started`, `cameOn` and
   `leftAt`.

`leftAt` is the minute he was substituted off or sent off (yellow-red or red),
`null` if he was on at the final whistle. `minutes` is exit minus entry on the
event clock, which stops at 45 for the first half: first-half stoppage time is
not in it. So it runs below Kickbase's own figure in the performance feed and
the rankings, usually by 0–4 minutes, by up to ~10 after a long first-half
stoppage.

A matchday appears once all its fixtures are finished, and is refreshed on
every run while Kickbase may still correct points. Once 30 hours have passed
since its last kickoff it is fetched one last time and marked `final: true`; it never changes
after that.

## How it works

```
kickbase-xp fetch    # Kickbase v4 API  ->  data/history.sqlite
kickbase-xp predict  # features -> two-stage model -> next matchday (stdout)
kickbase-xp publish  # ...and write site/v1/*.json (a started matchday is
                     # served frozen from data/forecasts/, not re-forecast)
kickbase-xp run      # fetch + publish, i.e. what the scheduled Action does
kickbase-xp backfill-forecasts  # recreate the stored forecast of started
                     # matchdays that have none (one-off, re-runnable)
kickbase-xp validate # walk-forward MAE vs. the baselines (local, one-time)
kickbase-xp features # dump the feature matrix for inspection
```

### 1. Data layer — `fetch.py`, `db.py`

Login, then the league table (which doubles as the team list), one team
profile per club for the player universe, per-player performance history,
the fixture list, the per-player match events (below) and market-value
history. Requests are throttled and retried; this is an unofficial API and
the pipeline is a guest on it.

**Rate limit.** Kickbase sits behind Cloudflare: 1,200 requests in a rolling
minute, then a `429` with `Retry-After: 60` and a block that lasts the full
minute (measured 2026-12-16; 15 requests a second sustained was fine). The
client waits out a `429` for as long as `Retry-After` says (60 s when it says
nothing), plus a second, so hitting the limit costs a minute, not the run. The
scheduled job runs at `--delay 0.15`, about 300 requests a minute.

Everything lands in `data/history.sqlite`. The performance endpoint replays
a player's full career on every call, so the first run *is* the backfill.

**What gets committed, and why it is not the database.** The plan called for
committing the SQLite file so history survives ephemeral Action runners. The
intent is right; the mechanism does not scale. The database is ~16 MB (4 MB
gzipped) and git cannot delta a re-VACUUMed binary blob, so a nightly commit
adds the whole thing again every night — over a gigabyte a year.

So the history is split by whether the API can re-serve it:

- **Re-derivable** — performances, fixtures, squads. `data/history.sqlite` is
  a pure cache and is *not* committed.
- **Perishable** — what a player's status and market value were *on a given
  day*. The API only ever answers "right now", and market-value history is
  capped at 365 days. Miss a day and it is gone.

The perishable slice is one row per player per day, so it goes to
`data/snapshots/YYYY-MM-DD.csv.gz`: **4 KB for all 461 players**, one file
per day. Each of the day's runs rewrites it, so the 22:20 UTC one stands, and
it is never touched after that day. As the archive ages it also reaches further back than the API's
own 365-day window, so the feed's market-value history becomes better than
what Kickbase exposes.

**Match events — `events.py`.** The points breakdown is the third kind: the
API can re-serve it, but only one player and one matchday per request, about
370 requests per matchday. So it is fetched once and committed too:

- *Who:* `/v4/matches/{id}/details` lists both clubs' starters and benches,
  nine requests per matchday. That includes players who have since left the
  league, whom `performances` (today's squads only) would miss. Each listed
  player is then asked for via
  `/v4/competitions/1/playercenter/{playerId}?dayNumber={md}`, and only those
  who were on the pitch are kept, about 285 per matchday.
- *When:* every matchday whose fixtures are all finished (`st == 2`) and that
  is not final yet. Kickbase revises points for a day or two after the final
  whistle (`att: 3`), so a matchday is re-fetched on every run until 30
  hours after its last kickoff, then marked final and never fetched again.
- *Storage:* `data/events/{seasonId}/{md}.csv.gz`, the raw entries (not the
  summaries, so a changed rule can be replayed without Kickbase), one row per
  entry, ~110 KB per matchday. Written with the same deterministic gzip as
  the snapshots and only when the content changed, so an unchanged re-fetch
  commits nothing. `data/events/{seasonId}/index.json` records which
  matchdays are final. `publish` reads only these files, so a `skip_fetch`
  run still publishes the events.
- *Backfill:* the first run finds every played matchday without a file. It
  fetches at most `--events-backfill` (default 6) of those per run, oldest
  first, and later runs continue; matchdays in their correction window are
  always refreshed. One matchday takes about 75 seconds.
- `--skip-events` leaves the step out.

**Two things the feed does that will bite you if you miss them:**

- Season ids are global, not per-competition. A player's 2. Bundesliga, La
  Liga or MLS seasons arrive in the same list, with ids *interleaved* among
  the Bundesliga ones — the current 2. Bundesliga season (43) outranks the
  current Bundesliga one (42). Only the season's `n` field tells them apart,
  so it is stored per row and filtered on everywhere.
- A finished match with no minutes entry means the player was not involved,
  which is a 0, not a missing value. Distinguishing that from a genuinely
  scheduled fixture is what `completed` does. A kicked-off fixture the
  history has not caught up with (`st == 0`, no minutes) is *unknown* and
  never trained on.
- The per-match `st` is the real lineup: `5` started (exactly eleven per
  team), `3` came on, `4` unused bench, `1` not in the squad, `0` not yet
  played. The `started`/`played`/`in_squad` labels come from it; minutes
  only back it up, for the 2021/22 season where some subs are filed as `4`.

### 2. Features — `features.py`

Every feature is computed from information available *strictly before* the
kickoff of the row it describes, enforced by a per-player `shift(1)` over a
chronologically sorted frame. Finished and scheduled matchdays go through the
same code path, so training and inference cannot drift apart.

| Group | Features |
|---|---|
| Form | rolling mean/median points (3/5/10), volatility, last result, form over the last N *appearances*, season and career means |
| Playing time | rolling minutes, play/start/squad share over 5/10, last match's role, start streak, season shares, games played, days since last match |
| Role | position, matchday |
| Competition for places | start rank among teammates at the position, the team's usual starters there, rank minus slots, team rotation rate |
| Market | log market value, 7- and 30-day momentum |
| Fixture | home/away, opponent points allowed to this position, opponent and own team strength |

**Opponent strength without external data.** "Points conceded to forwards"
needs no xG feed: it is literally the average score of the opposing team's
forwards in that team's past fixtures. Same source, better aligned to the
target than a league table would be. Estimates are shrunk toward the team's
value last season, falling back to the league's *previous* seasons — never a
mean over the whole dataset, which would quietly leak the future into
matchday 1.

**Market value as free crowd knowledge.** MV reacts to press conferences and
rotation rumours that are invisible in the API. Reading its 7-day momentum
imports community knowledge without importing a dependency.

### 3. Model — `model.py`, `train.py`

Two stages, because this is two problems:

1. **Playing time** — three classifiers, for `P(in squad)`, `P(plays)` and
   `P(starts)`, trained on the feed's real lineup labels. Most of the
   predictable signal lives here; a bench player predicted at 180 points is
   worse than useless.
2. **Points given playing** — a mean regressor plus nine quantile regressors,
   which is where the floor and ceiling come from.

Retrained from scratch on every run. ~23k rows trains in seconds, so there
are no model artifacts to version, no drift handling, and the model always
sees everything up to last night.

**Status is a hard override, not a feature.** The fit/injured/suspended flag
is only ever known for *today*, so training on it would leak. It is applied
afterwards as a cap on all three probabilities: suspended → 0,
injured → 0.02, questionable → 0.5. The model's own belief is kept in the
`…Raw` fields for debugging.

### 3b. Lineups — `lineups.py`

Turns per-player probabilities into one team sheet per club: the usual shape,
the XI that maximises summed pStart within it, tiers, depth ranks and rival
links. See [Lineups](#lineups) above.

### 4. Validation — `validate.py`, `baselines.py`

Walk-forward: for each matchday, train only on what kicked off before it,
predict it, score it. Run locally, not in the Action.

Baselines to beat, from the plan:

1. `form_x_startshare` — last-5 form × start share
2. `rolling_mean_5` — the dumbest thing that could work
3. `position_average`

The walk-forward also scores stage 1 as classifiers (log loss and Brier
against the rolling share and last-match baselines), calibrates the lineup
tiers against what actually happened, and counts correct starters out of 11
against simply repeating the team's last XI. `--historical-status` applies
the archived status of the day before kickoff, where a snapshot exists.

Plan §6.3 says: if the model cannot beat naive form, ship the heuristic. That
is not a footnote here — it is wired in. Every run that trains re-checks the model
against `form_x_startshare` on the most recent matchdays and demotes itself if
it loses, recording the choice in `/v1/index.json` as `predictor`. A model
that degrades mid-season stops shipping instead of quietly shipping worse
numbers.

### 5. Publishing — `publish.py`

Static JSON to `site/`, deployed to Pages as an artifact (no committed build
output). `NaN` never reaches the output; it becomes `null`, because
`NaN` is invalid JSON that many clients reject outright.

**Forecast store — `forecasts.py`.** The site is rebuilt from scratch on every
run, so the forecast of each matchday is also committed, as
`data/forecasts/{seasonId}/{matchday}.json` (~470 KB, ~60 KB gzipped). The file
holds everything published for that matchday: the player entries, the
per-player feature digests and the lineups. Every run that begins before the
matchday's first kickoff overwrites it; no run after that writes it again, and
the publisher serves the file as it is, without a model. See
[Freeze at first kickoff](#freeze-at-first-kickoff).

**Accuracy — `accuracy.py`.** Plain arithmetic over a stored forecast and the
rankings table; see [Accuracy](#accuracy).

### 6. Automation — `.github/workflows/forecast.yml`

Four runs a day:

| When | Why |
|---|---|
| 22:20 UTC | after the ~22:00 CET market-value update |
| 14:30, 17:30, 19:30 Europe/Berlin | about an hour before the usual kickoffs (Sat 15:30, Tue 18:30, Fri 20:30), so the forecast that gets frozen is a fresh one |

GitHub can start a scheduled job late, hence the hour of margin; a run that
still begins after kickoff changes nothing. Cron is UTC and Berlin switches
between UTC+1 and UTC+2, so both sets of UTC times are scheduled (12:30,
15:30, 17:30 and 13:30, 16:30, 18:30) and a `gate` job lets through only the
set that matches Berlin's UTC offset that day. It decides by which cron line
fired, not by the clock, so a late start cannot pick the wrong set.

Each run: tests, fetch, train (unless the current matchday has started),
publish, commit the day's snapshot, any changed events files and the forecast
(`data/snapshots`, `data/events`, `data/forecasts`), deploy to Pages. While a
matchday is being played, snapshots, events and rankings are fetched and
published as usual; only its forecast stands still.

`workflow_dispatch` takes:

- `matchday`: forecast this one instead of the next. For a matchday that has
  kicked off this republishes its frozen forecast and changes nothing, unless
- `overwrite_frozen` is set (`--overwrite-frozen` on the CLI): the stored
  forecast is replaced by one recreated as of just before its first kickoff
  and marked `backfilled`.
- `skip_fetch`: re-publish without touching the API. Nothing is committed.
- `events_backfill`: the number of matchdays without an events file to fetch
  in that run: `34` backfills a whole season in one go, about 45 minutes on
  top of the usual run (the job's timeout is 90 minutes).
- `forecast_backfill`: run `kickbase-xp backfill-forecasts` first.

**Backfilling forecasts.** Matchdays played before the store existed have no
forecast. `kickbase-xp backfill-forecasts` recreates one for every started
matchday without a file: the model runs with its clock set one minute before
that matchday's first kickoff, and with the player status and market value of
the last daily snapshot from before the kickoff day (the same day's snapshot
is written at 22:20 UTC, after a Friday kickoff). These files are marked
`backfilled: true`. The command is never part of a scheduled run, takes about
a minute per matchday, and can be re-run: it recreates its own files and keeps
any forecast that was really served, unless `--overwrite-frozen` is given.
`--matchday N` limits it to one. Two things a backfill cannot restore: status
before the first snapshot (2026-09-10; players are then `unknown` and treated
as fit), and players who have since left the league.

## Setup

```bash
uv sync --extra dev
printf 'KICK_EMAIL=you@example.com\nKICK_PASS=...\n' > .env
uv run kickbase-xp fetch      # ~4 min for 461 players, plus ~75 s per events matchday
uv run kickbase-xp predict
```

`.env` is gitignored and only used locally. In CI the credentials come from
the repository secrets `KICK_EMAIL` and `KICK_PASS`.

GitHub Pages on the free plan requires a **public** repository. That means
the predictions are public — arguably the point.

## Results

Walk-forward on the 2025/26 season, 29 matchdays, 8,224 predictions — full
write-up in [docs/validation.md](docs/validation.md).

| Predictor | MAE | RMSE | Spearman |
|---|---|---|---|
| **two_stage_lgbm** | **37.34** | **55.73** | **0.618** |
| form_x_startshare (baseline 1) | 39.83 | 62.20 | 0.513 |
| rolling_mean_5 | 40.51 | 60.48 | 0.527 |
| position_average (baseline 2) | 52.84 | 66.30 | 0.124 |

The model clears both baselines, winning 25 of 29 matchdays. The MAE gain is
modest (−6%); the rank correlation going from 0.51 to 0.62 is the number that
matters, because nobody picks a squad by absolute points — they pick the best
available player at a position.

The expected lineups get 9.5 of 11 starters right against 8.8 for "same XI
as last week", and players tiered `sure` start 89% of the time. On the one
matchday where LigaInsider's tiers are still on record, the model's top tier
was as reliable as theirs. Details in [docs/validation.md](docs/validation.md).

## Known limitations

- **Survivorship bias.** The feed only replays players who are on a squad
  *today*, so historical matchdays are missing everyone who has since left the
  league. Recent seasons are barely affected; older ones look like a league of
  a few hundred survivors, which is part of why training defaults to the last
  four seasons (`--seasons`). The rankings inherit this: a player who leaves
  the league mid-season drops out of earlier matchdays too.
- **No lineup news.** Surprise rotations are invisible until the market value
  reacts. The accuracy ceiling is below LigaInsider's, and the two-stage split
  is what keeps that error contained in the playing-time model rather than
  smeared across the points estimate.
- **Status has no history.** Only today's flag is available, so it can only be
  an override. The daily `status_snapshots` table is accumulating the
  history that would make it a real feature in v2.
- **`lineup_prob`** was a LigaInsider-derived tier, stored but deliberately
  unused. Kickbase stopped serving it on 2026-09-17; the snapshots up to
  2026-09-16 keep it as a one-off benchmark for the lineup tiers.
- **A postponed match holds the current matchday.** The current matchday is
  the lowest one with a match that has not kicked off. A match moved weeks
  back keeps its matchday current, and since that matchday has started, its
  forecast stays frozen and the next matchday is not forecast until then
  (`--matchday` forecasts it by hand).
- **Events of a player who changed clubs.** `playercenter` answers for the
  fixture of the player's *current* club on that day number. A player who
  moved between Bundesliga clubs after a matchday is therefore missing from
  it if that matchday was first fetched after the move. Only a backfill hits
  this (in the 2026/27 backfill: one substitute on matchday 1); a re-fetch
  keeps what an earlier fetch stored.
- **Events minutes leave out first-half stoppage time** (see [Events](#events)).
- **Lineups cannot see news.** A late injury, a new signing without history
  or a coach resting players for a European week only shows up once the
  status flag or the market value moves.

## Later (v2+)

- SHAP contributions per player in the JSON
- Multi-matchday horizon for transfer planning
- Status history as a trained feature, once enough snapshots have accumulated
- 2. Bundesliga (the data is already being stored and labelled)
