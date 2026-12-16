"""Milestone 5 -- write the static JSON API.

The published tree is the product. It is versioned under `/v1/` from the very
first run: consumers (the Kickbase web app first) pin a path, and a schema
change later becomes `/v2/` rather than a silent breakage.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import POSITIONS
from .events import EVENT_FIELDS, MatchdayEvents, id_key, summarise
from .lineups import (
    FORMATION_WINDOW,
    TIERS,
    MatchdayLineups,
    TeamLineup,
    formation_label,
    lineups_for_run,
)
from .openapi import SPEC_MEDIA_TYPE, build_spec
from .rankings import TOP_N, MatchdayStatus, SeasonRankings, ranked
from .train import PredictionRun

log = logging.getLogger(__name__)

API_VERSION = "v1"


def _num(value: Any, digits: int = 1) -> float | None:
    """JSON-safe rounding. NaN/Inf become null rather than invalid JSON."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    # `+ 0.0` folds -0.0 into 0.0; a published "-0.0" reads like a bug.
    return round(f, digits) + 0.0


def _int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return int(f) if math.isfinite(f) else None


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=False),
        encoding="utf-8",
    )


def _player_name(row: pd.Series) -> str:
    first = (row.get("first_name") or "").strip()
    last = (row.get("last_name") or "").strip()
    return f"{first} {last}".strip() or last or str(row["player_id"])


def player_entry(row: pd.Series, generated_at: str) -> dict[str, Any]:
    """One player as published. Field names are part of the v1 contract."""
    return {
        "playerId": str(row["player_id"]),
        "name": _player_name(row),
        "teamId": str(row["team_id"]) if row.get("team_id") else None,
        "teamName": row.get("team_name"),
        "opponentTeamId": str(row["opponent_team_id"]) if row.get("opponent_team_id") else None,
        "isHome": bool(row.get("is_home")) if row.get("is_home") is not None else None,
        "position": row.get("position_label"),
        "matchday": _int(row.get("matchday")),
        "xP": _num(row.get("xP")),
        "p20": _num(row.get("p20")),
        "p50": _num(row.get("p50")),
        "p80": _num(row.get("p80")),
        "pStart": _num(row.get("p_start"), 3),
        "pPlay": _num(row.get("p_play"), 3),
        # Before the status override, so a consumer can tell "the model thinks
        # he is a starter but he is injured" from "the model benched him".
        "pPlayRaw": _num(row.get("p_play_raw"), 3),
        "pStartRaw": _num(row.get("p_start_raw"), 3),
        "pSquad": _num(row.get("p_squad"), 3),
        "pSquadRaw": _num(row.get("p_squad_raw"), 3),
        "pointsGivenPlay": _num(row.get("points_given_play")),
        "status": row.get("status_label"),
        "marketValue": _int(row.get("market_value")),
        "kickoff": _kickoff(row.get("kickoff")),
        "generatedAt": generated_at,
    }


def _kickoff(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if ts is pd.NaT or pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _player_detail(row: pd.Series, entry: dict[str, Any], features: dict[str, Any]) -> dict:
    return {**entry, "features": features}


FEATURE_DIGEST = [
    "pts_mean_5",
    "pts_app_mean_5",
    "min_mean_5",
    "start_share_5",
    "play_share_5",
    "pts_std_5",
    "season_pts_mean",
    "mv_trend_7",
    "opp_allowed_pos",
    "team_scored_all",
]


def _ranking_entry(row: pd.Series, scope: str) -> dict[str, Any]:
    entry = {
        "rank": int(row["rank"]),
        "playerId": str(row["player_id"]),
        "name": _player_name(row),
        "teamId": str(row["team_id"]) if row.get("team_id") else None,
        "teamName": row.get("team_name"),
        "position": row.get("position_label") if isinstance(row.get("position_label"), str) else None,
        "points": _int(row["points"]),
        "minutes": _int(row.get("minutes")),
    }
    if scope == "season":
        appearances = int(row["appearances"])
        entry["appearances"] = appearances
        entry["pointsPerAppearance"] = _num(row["points"] / appearances) if appearances else None
    return entry


def _ranking_lists(table: pd.DataFrame, scope: str) -> dict[str, Any]:
    def entries(position: str | None) -> list[dict[str, Any]]:
        return [_ranking_entry(r, scope) for _, r in ranked(table, position=position).iterrows()]

    return {
        "overall": entries(None),
        "byPosition": {label: entries(label) for label in POSITIONS.values()},
    }


def _status_fields(status: MatchdayStatus) -> dict[str, Any]:
    return {
        "matchday": status.matchday,
        "complete": status.complete,
        "matchesPlayed": status.matches_played,
        "matchesTotal": status.matches_total,
    }


def publish_rankings(rankings: SeasonRankings, version_dir: Path, generated_at: str) -> None:
    """`/v1/rankings/` -- actual points, per matchday and season to date."""
    root = version_dir / "rankings"
    latest = rankings.latest
    for scope, tables in (("matchday", rankings.per_matchday), ("season", rankings.cumulative)):
        for status in rankings.matchdays:
            # For `season`, `matchday` is the last one summed: totals over 1..matchday.
            payload = {
                "apiVersion": API_VERSION,
                "seasonId": rankings.season_id,
                "scope": scope,
                **_status_fields(status),
                "top": TOP_N,
                "generatedAt": generated_at,
                **_ranking_lists(tables[status.matchday], scope),
            }
            _write(root / scope / f"{status.matchday}.json", payload)
            if status is latest:
                _write(root / scope / "current.json", payload)

    _write(
        root / "index.json",
        {
            "apiVersion": API_VERSION,
            "seasonId": rankings.season_id,
            "generatedAt": generated_at,
            "top": TOP_N,
            "positions": list(POSITIONS.values()),
            "latestMatchday": latest.matchday if latest else None,
            "matchdays": [_status_fields(s) for s in rankings.matchdays],
            "endpoints": {
                "matchday": f"/{API_VERSION}/rankings/matchday/{{matchday}}.json",
                "currentMatchday": f"/{API_VERSION}/rankings/matchday/current.json",
                "season": f"/{API_VERSION}/rankings/season/{{matchday}}.json",
                "currentSeason": f"/{API_VERSION}/rankings/season/current.json",
            },
        },
    )


def events_entry(pm) -> dict[str, Any]:
    """One player on one matchday. Keyed by player id in the file, so no id here.

    `events` maps each event type id to `[count, points]` (`EVENT_FIELDS`),
    scoring entries only, reversal pairs removed.
    """
    summary = summarise(pm)
    return {
        "teamId": pm.team_id,
        "matchId": pm.match_id,
        "points": pm.points if pm.points is not None else 0,
        "minutes": summary.minutes,
        "started": summary.started,
        "cameOn": summary.came_on,
        "leftAt": summary.left_at,
        "events": {str(eti): [count, points] for eti, (count, points) in summary.events.items()},
    }


def events_payload(md: MatchdayEvents, generated_at: str) -> dict[str, Any]:
    players = {}
    for pm in sorted(md.players, key=lambda p: id_key(p.player_id)):
        if summarise(pm).on_pitch:
            players[pm.player_id] = events_entry(pm)
    return {
        "apiVersion": API_VERSION,
        "seasonId": md.season_id,
        "matchday": md.matchday,
        "final": md.final,
        "generatedAt": generated_at,
        "eventFields": list(EVENT_FIELDS),
        "count": len(players),
        "players": players,
    }


def publish_events(
    season: list[MatchdayEvents], season_id: str, version_dir: Path, generated_at: str
) -> None:
    """`/v1/events/` -- per-player match events, one file per matchday."""
    root = version_dir / "events"
    listed = []
    for md in season:
        payload = events_payload(md, generated_at)
        _write(root / "matchday" / f"{md.matchday}.json", payload)
        listed.append({"matchday": md.matchday, "final": md.final, "players": payload["count"]})
    _write(
        root / "index.json",
        {
            "apiVersion": API_VERSION,
            "seasonId": str(season_id),
            "generatedAt": generated_at,
            "eventFields": list(EVENT_FIELDS),
            "latestMatchday": listed[-1]["matchday"] if listed else None,
            "matchdays": listed,
            "endpoints": {
                "matchday": f"/{API_VERSION}/events/matchday/{{matchday}}.json",
            },
        },
    )


def _player_ref(player_id: Any, names: dict[str, str]) -> dict[str, str] | None:
    if player_id is None or (isinstance(player_id, float) and math.isnan(player_id)):
        return None
    pid = str(player_id)
    return {"playerId": pid, "name": names.get(pid, pid)}


def lineup_entry(row: pd.Series, names: dict[str, str]) -> dict[str, Any]:
    """One squad player on a team sheet. Field names are part of the v1 contract."""
    return {
        "playerId": str(row["player_id"]),
        "name": _player_name(row),
        "position": row.get("position_label") if isinstance(row.get("position_label"), str)
        else POSITIONS.get(_int(row.get("position"))),
        "status": row.get("status_label") if isinstance(row.get("status_label"), str) else None,
        "tier": row["tier"],
        "depthRank": int(row["depth_rank"]),
        "inLineup": bool(row["in_lineup"]),
        "pStart": _num(row.get("p_start"), 3),
        "pStartRaw": _num(row.get("p_start_raw"), 3),
        "pPlay": _num(row.get("p_play"), 3),
        "pPlayRaw": _num(row.get("p_play_raw"), 3),
        "pSquad": _num(row.get("p_squad"), 3),
        "pSquadRaw": _num(row.get("p_squad_raw"), 3),
        "replaces": _player_ref(row.get("replaces"), names),
        "replacedBy": _player_ref(row.get("replaced_by"), names),
        "xP": _num(row.get("xP")),
        "p20": _num(row.get("p20")),
        "p80": _num(row.get("p80")),
        "marketValue": _int(row.get("market_value")),
    }


def _team_lineup_payload(
    team: TeamLineup, run: PredictionRun, generated_at: str
) -> dict[str, Any]:
    players = team.players
    names = {str(r["player_id"]): _player_name(r) for _, r in players.iterrows()}
    entries = [lineup_entry(r, names) for _, r in players.iterrows()]
    lineup = {label: [] for label in POSITIONS.values()}
    bench, out = [], []
    for entry in entries:
        if entry["inLineup"]:
            lineup[entry["position"]].append(entry)
        elif entry["tier"] == "out":
            out.append(entry)
        else:
            bench.append(entry)
    confidence = team.confidence
    return {
        "apiVersion": API_VERSION,
        "seasonId": str(run.season_id),
        "matchday": run.matchday,
        "generatedAt": generated_at,
        "predictor": run.metadata.get("predictor"),
        "teamId": team.team_id,
        "teamName": team.team_name,
        "opponentTeamId": team.opponent_team_id,
        "opponentTeamName": team.opponent_team_name,
        "isHome": team.is_home,
        "kickoff": _kickoff(team.kickoff),
        "summary": {
            "formation": team.formation,
            "counts": team.counts,
            "formationSource": team.bounds.source,
            "usualFormation": formation_label(team.bounds.mode),
            "formationHistory": list(team.bounds.history),
            "squadSize": len(entries),
            "confidence": _num(confidence, 3),
            "tiers": team.tier_counts,
        },
        "lineup": lineup,
        "bench": bench,
        "out": out,
    }


def publish_lineups(
    lineups: MatchdayLineups, run: PredictionRun, version_dir: Path, generated_at: str
) -> None:
    """`/v1/lineups/` -- expected XI, bench and absentees per team."""
    root = version_dir / "lineups"
    teams = []
    for team in lineups.teams:
        payload = _team_lineup_payload(team, run, generated_at)
        _write(root / str(run.matchday) / f"{team.team_id}.json", payload)
        _write(root / "current" / f"{team.team_id}.json", payload)
        teams.append(
            {
                "teamId": team.team_id,
                "teamName": team.team_name,
                "opponentTeamId": team.opponent_team_id,
                "isHome": team.is_home,
                "kickoff": _kickoff(team.kickoff),
                "formation": team.formation,
                "formationSource": team.bounds.source,
                "confidence": _num(team.confidence, 3),
                "path": f"/{API_VERSION}/lineups/{run.matchday}/{team.team_id}.json",
            }
        )
    _write(
        root / "index.json",
        {
            "apiVersion": API_VERSION,
            "seasonId": str(run.season_id),
            "matchday": run.matchday,
            "generatedAt": generated_at,
            "predictor": run.metadata.get("predictor"),
            "tiers": list(TIERS),
            "positions": list(POSITIONS.values()),
            "formationWindow": FORMATION_WINDOW,
            "teams": teams,
            "endpoints": {
                "team": f"/{API_VERSION}/lineups/{{matchday}}/{{teamId}}.json",
                "currentTeam": f"/{API_VERSION}/lineups/current/{{teamId}}.json",
            },
        },
    )


def publish(
    run: PredictionRun,
    out_dir: Path,
    *,
    feature_rows: pd.DataFrame | None = None,
    rankings: SeasonRankings | None = None,
    events: list[MatchdayEvents] | None = None,
    base_url: str | None = None,
    clean: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    version_dir = out_dir / API_VERSION
    if clean and version_dir.exists():
        shutil.rmtree(version_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # GitHub Pages must serve the tree verbatim, no Jekyll processing.
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    generated_at = run.metadata.get("generated_at") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    df = run.predictions
    entries = [player_entry(row, generated_at) for _, row in df.iterrows()]

    matchday_payload = {
        "apiVersion": API_VERSION,
        "seasonId": str(run.season_id),
        "matchday": run.matchday,
        "generatedAt": generated_at,
        "predictor": run.metadata.get("predictor"),
        "count": len(entries),
        "players": entries,
    }
    _write(version_dir / "matchday" / f"{run.matchday}.json", matchday_payload)
    _write(version_dir / "matchday" / "current.json", matchday_payload)

    feature_lookup: dict[str, dict[str, Any]] = {}
    if feature_rows is not None and not feature_rows.empty:
        for _, frow in feature_rows.iterrows():
            feature_lookup[str(frow["player_id"])] = {
                k: _num(frow.get(k), 3) for k in FEATURE_DIGEST if k in frow
            }

    for entry in entries:
        pid = entry["playerId"]
        _write(
            version_dir / "players" / f"{pid}.json",
            {
                "apiVersion": API_VERSION,
                **entry,
                "features": feature_lookup.get(pid, {}),
            },
        )

    _write(
        version_dir / "players" / "index.json",
        {
            "apiVersion": API_VERSION,
            "generatedAt": generated_at,
            "matchday": run.matchday,
            "players": [
                {
                    "playerId": e["playerId"],
                    "name": e["name"],
                    "teamId": e["teamId"],
                    "position": e["position"],
                    "xP": e["xP"],
                }
                for e in entries
            ],
        },
    )

    if rankings is not None:
        publish_rankings(rankings, version_dir, generated_at)

    publish_lineups(lineups_for_run(run), run, version_dir, generated_at)

    if events is not None:
        publish_events(events, str(run.season_id), version_dir, generated_at)

    _write(version_dir / "openapi.json", build_spec(API_VERSION, base_url=base_url))

    index_payload = {
        "apiVersion": API_VERSION,
        "seasonId": str(run.season_id),
        "matchday": run.matchday,
        "generatedAt": generated_at,
        "playerCount": len(entries),
        "predictor": run.metadata.get("predictor"),
        "model": run.metadata.get("model"),
        "topFeatures": run.metadata.get("top_features"),
        "recentValidation": run.metadata.get("selection"),
        "endpoints": {
            "openapi": f"/{API_VERSION}/openapi.json",
            "index": f"/{API_VERSION}/index.json",
            "currentMatchday": f"/{API_VERSION}/matchday/current.json",
            "matchday": f"/{API_VERSION}/matchday/{{matchday}}.json",
            "playerIndex": f"/{API_VERSION}/players/index.json",
            "player": f"/{API_VERSION}/players/{{playerId}}.json",
            "rankings": f"/{API_VERSION}/rankings/index.json",
            "matchdayRanking": f"/{API_VERSION}/rankings/matchday/{{matchday}}.json",
            "seasonRanking": f"/{API_VERSION}/rankings/season/{{matchday}}.json",
            "lineups": f"/{API_VERSION}/lineups/index.json",
            "teamLineup": f"/{API_VERSION}/lineups/{{matchday}}/{{teamId}}.json",
            "currentTeamLineup": f"/{API_VERSION}/lineups/current/{{teamId}}.json",
            "events": f"/{API_VERSION}/events/index.json",
            "matchdayEvents": f"/{API_VERSION}/events/matchday/{{matchday}}.json",
        },
        "notes": {
            "pointsScale": "Kickbase points, roughly -100..600 per matchday.",
            "xP": "P(plays) x E[points | plays].",
            "p20/p80": "Unconditional floor/ceiling: includes the chance of not playing.",
            "source": "Kickbase v4 API only -- no odds, xG or external lineup feeds.",
            "rankings": (
                "Actual points of the running season, top 100 overall and per position. "
                "`complete: false` marks a matchday still being played."
            ),
            "lineups": (
                "Expected XI per team by Kickbase position, plus bench and absentees. "
                "Tiers: " + ", ".join(TIERS) + ". `replaces`/`replacedBy` name the "
                "rival at the same position."
            ),
            "pStart": "P(in the starting XI). pPlay: P(plays at all). pSquad: P(in the matchday squad).",
            "events": (
                "Every player who was on the pitch, per finished matchday: points, minutes, "
                "started/cameOn/leftAt, and per Kickbase event type id (eti) "
                "[count, points], reversal pairs removed. `final: false` while Kickbase "
                "may still correct the points."
            ),
        },
    }
    _write(version_dir / "index.json", index_payload)
    _write(out_dir / "index.json", index_payload)
    (out_dir / "index.html").write_text(_landing_page(index_payload), encoding="utf-8")

    written = sum(1 for _ in version_dir.rglob("*.json"))
    log.info("published %d JSON files to %s", written, out_dir)
    return {"files": written, "out_dir": str(out_dir), "matchday": run.matchday}


def _landing_page(index_payload: dict[str, Any]) -> str:
    md = index_payload["matchday"]
    generated = index_payload["generatedAt"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>kickbase-xp — expected points API</title>
<link rel="service-desc" href="{API_VERSION}/openapi.json" type="{SPEC_MEDIA_TYPE}">
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.6 ui-sans-serif, system-ui, sans-serif; max-width: 46rem;
         margin: 0 auto; padding: 2.5rem 1.25rem; }}
  code, pre {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: .9em; }}
  pre {{ padding: .85rem 1rem; border-radius: .5rem; overflow-x: auto;
         background: color-mix(in srgb, currentColor 8%, transparent); }}
  h1 {{ font-size: 1.6rem; margin-bottom: .25rem; }}
  .sub {{ opacity: .7; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; }}
  td, th {{ text-align: left; padding: .35rem .6rem .35rem 0;
            border-bottom: 1px solid color-mix(in srgb, currentColor 15%, transparent); }}
</style></head><body>
<h1>kickbase-xp</h1>
<p class="sub">Expected Kickbase points for the next Bundesliga matchday.
Currently matchday <strong>{md}</strong>, generated {generated}.</p>
<p>Static JSON, rebuilt nightly, versioned under <code>/v1/</code>. Everything is
derived from the Kickbase v4 API alone — no betting odds, xG or external
lineup predictors.</p>
<h2>Endpoints</h2>
<p>Machine-readable: <a href="{API_VERSION}/openapi.json"><code>/v1/openapi.json</code></a>
(OpenAPI 3.1).</p>
<table>
<tr><th>Path</th><th>Contents</th></tr>
<tr><td><code>/v1/index.json</code></td><td>matchday, model metadata, recent validation</td></tr>
<tr><td><code>/v1/matchday/current.json</code></td><td>all players, sorted by xP</td></tr>
<tr><td><code>/v1/matchday/{{md}}.json</code></td><td>a specific matchday</td></tr>
<tr><td><code>/v1/players/index.json</code></td><td>compact player list</td></tr>
<tr><td><code>/v1/players/{{playerId}}.json</code></td><td>one player incl. key features</td></tr>
<tr><td><code>/v1/rankings/index.json</code></td><td>matchdays with actual-points rankings</td></tr>
<tr><td><code>/v1/rankings/matchday/{{md}}.json</code></td><td>top 100 on one matchday, overall and per position</td></tr>
<tr><td><code>/v1/rankings/season/{{md}}.json</code></td><td>top 100 season totals through matchday md</td></tr>
<tr><td><code>/v1/lineups/index.json</code></td><td>teams with an expected lineup for the next matchday</td></tr>
<tr><td><code>/v1/lineups/current/{{teamId}}.json</code></td><td>one team's expected XI, bench and absentees</td></tr>
<tr><td><code>/v1/lineups/{{md}}/{{teamId}}.json</code></td><td>the same, by matchday number</td></tr>
<tr><td><code>/v1/events/index.json</code></td><td>finished matchdays with per-player match events, and which are final</td></tr>
<tr><td><code>/v1/events/matchday/{{md}}.json</code></td><td>every player on the pitch that matchday: points, minutes, and count and points per event type</td></tr>
</table>
<h2>Reading the numbers</h2>
<pre>xP   = P(plays) × E[points | plays]
p20  = pessimistic case, includes the chance of not playing at all
p80  = ceiling
pStart = probability of being in the starting XI
pPlay  = probability of playing at all; pSquad = of making the matchday squad
tier   = sure · likely · coin_flip · bench · out (lineup files)</pre>
<p>Kickbase points run roughly −100…600 per matchday, so an xP of 140 is a solid
performance, not a typo.</p>
</body></html>
"""
