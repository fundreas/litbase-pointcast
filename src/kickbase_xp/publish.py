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

from . import accuracy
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


def stamp(moment: datetime) -> str:
    """A UTC instant as published: `2026-10-03T22:24:10Z`."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_stamp(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def _json_safe(value: Any) -> Any:
    """Model metadata with NaN/Inf turned into null, so it survives strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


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


def lineups_bundle(
    lineups: MatchdayLineups, run: PredictionRun, generated_at: str
) -> dict[str, Any]:
    """`/v1/lineups/` as payloads: the index and one file per team."""
    payloads = []
    teams = []
    for team in lineups.teams:
        payloads.append(_team_lineup_payload(team, run, generated_at))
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
    index = {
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
    }
    return {"index": index, "teams": payloads}


def build_forecast(
    run: PredictionRun,
    *,
    feature_rows: pd.DataFrame | None = None,
    first_kickoff: datetime | None = None,
    generated_at: str | None = None,
    backfilled: bool = False,
) -> dict[str, Any]:
    """Everything published for one matchday's forecast, as one JSON document.

    This is what `forecasts.py` stores and what `publish` writes out, so a
    frozen matchday is served from the file without a model. `frozen` is not
    in here: it depends on when the site is built, not on the forecast.
    """
    generated_at = (
        generated_at or run.metadata.get("generated_at") or stamp(datetime.now(timezone.utc))
    )
    df = run.predictions
    entries = [player_entry(row, generated_at) for _, row in df.iterrows()]
    if first_kickoff is None:
        kickoffs = pd.to_datetime(df["kickoff"], utc=True, errors="coerce").dropna()
        first_kickoff = kickoffs.min().to_pydatetime() if len(kickoffs) else None

    digests: dict[str, dict[str, Any]] = {}
    if feature_rows is not None and not feature_rows.empty:
        for _, frow in feature_rows.iterrows():
            digests[str(frow["player_id"])] = {
                k: _num(frow.get(k), 3) for k in FEATURE_DIGEST if k in frow
            }

    return _json_safe({
        "seasonId": str(run.season_id),
        "matchday": int(run.matchday),
        "generatedAt": generated_at,
        "firstKickoff": stamp(first_kickoff) if first_kickoff is not None else None,
        "backfilled": bool(backfilled),
        "predictor": run.metadata.get("predictor"),
        "model": _json_safe(run.metadata.get("model")),
        "topFeatures": _json_safe(run.metadata.get("top_features")),
        "recentValidation": _json_safe(run.metadata.get("selection")),
        "players": entries,
        "features": digests,
        "lineups": lineups_bundle(lineups_for_run(run), run, generated_at),
    })


def is_frozen(forecast: dict[str, Any], now: datetime) -> bool:
    """Whether the forecast's matchday has started: its first kickoff has passed."""
    first = _parse_stamp(forecast.get("firstKickoff"))
    return first is not None and first <= now


def matchday_payload(forecast: dict[str, Any], now: datetime) -> dict[str, Any]:
    """`/v1/matchday/{md}.json` from a stored forecast."""
    return {
        "apiVersion": API_VERSION,
        "seasonId": forecast["seasonId"],
        "matchday": forecast["matchday"],
        "generatedAt": forecast["generatedAt"],
        "frozen": is_frozen(forecast, now),
        "firstKickoff": forecast.get("firstKickoff"),
        "backfilled": bool(forecast.get("backfilled")),
        "predictor": forecast.get("predictor"),
        "count": len(forecast["players"]),
        "players": forecast["players"],
    }


def publish_accuracy(
    forecasts: dict[int, dict[str, Any]],
    rankings: SeasonRankings,
    events: list[MatchdayEvents],
    version_dir: Path,
    now: datetime,
) -> list[int]:
    """`/v1/accuracy/` -- frozen forecast vs. actual points.

    Only for matchdays whose forecast is frozen and whose events are final,
    i.e. once Kickbase no longer corrects the points.
    """
    root = version_dir / "accuracy"
    generated_at = stamp(now)
    final = {md.matchday for md in events if md.final}
    rows_by_md: dict[int, list[dict[str, Any]]] = {}
    for md, forecast in sorted(forecasts.items()):
        if md not in final or md not in rankings.per_matchday or not is_frozen(forecast, now):
            continue
        body = accuracy.matchday_accuracy(forecast, rankings.per_matchday[md])
        rows_by_md[md] = body["players"]
        _write(
            root / "matchday" / f"{md}.json",
            {
                "apiVersion": API_VERSION,
                "seasonId": forecast["seasonId"],
                "matchday": md,
                "generatedAt": generated_at,
                "forecastGeneratedAt": forecast["generatedAt"],
                "firstKickoff": forecast.get("firstKickoff"),
                "backfilled": bool(forecast.get("backfilled")),
                "predictor": forecast.get("predictor"),
                **body,
            },
        )

    season = accuracy.season_accuracy(rows_by_md)
    _write(
        root / "index.json",
        {
            "apiVersion": API_VERSION,
            "seasonId": rankings.season_id,
            "generatedAt": generated_at,
            "latestMatchday": max(rows_by_md) if rows_by_md else None,
            "summary": season["summary"],
            "matchdays": [
                {
                    "matchday": md,
                    "backfilled": bool(forecasts[md].get("backfilled")),
                    "firstKickoff": forecasts[md].get("firstKickoff"),
                    **scopes,
                }
                for md, scopes in season["matchdays"].items()
            ],
            "players": season["players"],
            "endpoints": {
                "matchday": f"/{API_VERSION}/accuracy/matchday/{{matchday}}.json",
            },
        },
    )
    return sorted(rows_by_md)


def publish(
    run: PredictionRun | None,
    out_dir: Path,
    *,
    feature_rows: pd.DataFrame | None = None,
    rankings: SeasonRankings | None = None,
    events: list[MatchdayEvents] | None = None,
    base_url: str | None = None,
    clean: bool = True,
    forecast: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write the whole tree.

    `forecast` is the current matchday's (`build_forecast`, possibly loaded
    from the store); without it one is built from `run`. `history` is every
    other stored forecast of the season, published alongside. `now` is when
    the run began: it stamps what is rebuilt on every run (rankings, events,
    accuracy, the index) and decides `frozen`. A forecast keeps its own
    `generatedAt`.
    """
    if forecast is None:
        if run is None:
            raise ValueError("publish needs a run or a forecast")
        forecast = build_forecast(run, feature_rows=feature_rows)
    out_dir = Path(out_dir)
    version_dir = out_dir / API_VERSION
    if clean and version_dir.exists():
        shutil.rmtree(version_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # GitHub Pages must serve the tree verbatim, no Jekyll processing.
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    now = now or _parse_stamp(forecast["generatedAt"])
    generated_at = stamp(now)
    season_id = forecast["seasonId"]
    matchday = forecast["matchday"]
    entries = forecast["players"]

    stored = {
        int(f["matchday"]): f for f in (history or []) if str(f["seasonId"]) == str(season_id)
    }
    stored[matchday] = forecast
    for md, fc in sorted(stored.items()):
        _write(version_dir / "matchday" / f"{md}.json", matchday_payload(fc, now))
        for team in fc["lineups"]["teams"]:
            _write(version_dir / "lineups" / str(md) / f"{team['teamId']}.json", team)
    _write(version_dir / "matchday" / "current.json", matchday_payload(forecast, now))
    for team in forecast["lineups"]["teams"]:
        _write(version_dir / "lineups" / "current" / f"{team['teamId']}.json", team)
    _write(version_dir / "lineups" / "index.json", forecast["lineups"]["index"])

    for entry in entries:
        pid = entry["playerId"]
        _write(
            version_dir / "players" / f"{pid}.json",
            {
                "apiVersion": API_VERSION,
                **entry,
                "features": forecast["features"].get(pid, {}),
            },
        )

    _write(
        version_dir / "players" / "index.json",
        {
            "apiVersion": API_VERSION,
            "generatedAt": forecast["generatedAt"],
            "matchday": matchday,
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

    if events is not None:
        publish_events(events, str(season_id), version_dir, generated_at)

    if rankings is not None and events is not None:
        publish_accuracy(stored, rankings, events, version_dir, now)

    _write(version_dir / "openapi.json", build_spec(API_VERSION, base_url=base_url))

    index_payload = {
        "apiVersion": API_VERSION,
        "seasonId": season_id,
        "matchday": matchday,
        "generatedAt": generated_at,
        "forecastGeneratedAt": forecast["generatedAt"],
        "frozen": is_frozen(forecast, now),
        "playerCount": len(entries),
        "predictor": forecast.get("predictor"),
        "model": forecast.get("model"),
        "topFeatures": forecast.get("topFeatures"),
        "recentValidation": forecast.get("recentValidation"),
        "matchdays": [
            {
                "matchday": md,
                "frozen": is_frozen(fc, now),
                "firstKickoff": fc.get("firstKickoff"),
                "backfilled": bool(fc.get("backfilled")),
                "generatedAt": fc["generatedAt"],
            }
            for md, fc in sorted(stored.items())
        ],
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
            "accuracy": f"/{API_VERSION}/accuracy/index.json",
            "matchdayAccuracy": f"/{API_VERSION}/accuracy/matchday/{{matchday}}.json",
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
            "freeze": (
                "A matchday's forecast is frozen at the first kickoff of any of its "
                "matches (`firstKickoff`): from then on no figure for it changes, for any "
                "player. Every stored matchday stays published. `backfilled: true` marks a "
                "forecast recreated afterwards as of just before kickoff, not one that "
                "was served at the time."
            ),
            "accuracy": (
                "Frozen forecast vs. actual points, per matchday once its events are "
                "final and for the season to date: error = actual - xP, mean absolute "
                "error, bias (mean error) and the share of actuals inside p20..p80, over "
                "all forecast players and over those who played."
            ),
        },
    }
    _write(version_dir / "index.json", index_payload)
    _write(out_dir / "index.json", index_payload)
    (out_dir / "index.html").write_text(_landing_page(index_payload), encoding="utf-8")

    written = sum(1 for _ in version_dir.rglob("*.json"))
    log.info("published %d JSON files to %s", written, out_dir)
    return {"files": written, "out_dir": str(out_dir), "matchday": matchday}


def _landing_page(index_payload: dict[str, Any]) -> str:
    md = index_payload["matchday"]
    generated = index_payload["forecastGeneratedAt"]
    frozen = " (frozen at first kickoff)" if index_payload["frozen"] else ""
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
Currently matchday <strong>{md}</strong>, forecast of {generated}{frozen}.</p>
<p>Static JSON, rebuilt several times a day, versioned under <code>/v1/</code>. Everything is
derived from the Kickbase v4 API alone — no betting odds, xG or external
lineup predictors.</p>
<h2>Endpoints</h2>
<p>Machine-readable: <a href="{API_VERSION}/openapi.json"><code>/v1/openapi.json</code></a>
(OpenAPI 3.1).</p>
<table>
<tr><th>Path</th><th>Contents</th></tr>
<tr><td><code>/v1/index.json</code></td><td>matchday, model metadata, recent validation</td></tr>
<tr><td><code>/v1/matchday/current.json</code></td><td>all players, sorted by xP</td></tr>
<tr><td><code>/v1/matchday/{{md}}.json</code></td><td>any matchday of the season; frozen at its first kickoff</td></tr>
<tr><td><code>/v1/players/index.json</code></td><td>compact player list</td></tr>
<tr><td><code>/v1/players/{{playerId}}.json</code></td><td>one player incl. key features</td></tr>
<tr><td><code>/v1/rankings/index.json</code></td><td>matchdays with actual-points rankings</td></tr>
<tr><td><code>/v1/rankings/matchday/{{md}}.json</code></td><td>top 100 on one matchday, overall and per position</td></tr>
<tr><td><code>/v1/rankings/season/{{md}}.json</code></td><td>top 100 season totals through matchday md</td></tr>
<tr><td><code>/v1/lineups/index.json</code></td><td>teams with an expected lineup for the next matchday</td></tr>
<tr><td><code>/v1/lineups/current/{{teamId}}.json</code></td><td>one team's expected XI, bench and absentees</td></tr>
<tr><td><code>/v1/lineups/{{md}}/{{teamId}}.json</code></td><td>the same, by matchday number, past matchdays included</td></tr>
<tr><td><code>/v1/events/index.json</code></td><td>finished matchdays with per-player match events, and which are final</td></tr>
<tr><td><code>/v1/events/matchday/{{md}}.json</code></td><td>every player on the pitch that matchday: points, minutes, and count and points per event type</td></tr>
<tr><td><code>/v1/accuracy/index.json</code></td><td>season to date: frozen forecast vs. actual points, per matchday and per player</td></tr>
<tr><td><code>/v1/accuracy/matchday/{{md}}.json</code></td><td>one final matchday: every player's forecast, actual points and error, with summaries by position and team</td></tr>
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
