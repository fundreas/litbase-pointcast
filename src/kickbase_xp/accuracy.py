"""Frozen forecast against actual points.

Pure arithmetic over two things that already exist: a stored forecast
(`forecasts.py`) and the matchday table behind `/v1/rankings`
(`rankings.matchday_table`), so the actual points here and there agree.

Every player in the forecast gets a row. One who took no part scored 0, which
is what a manager who fielded him got. A player who scored but was not in the
forecast has no row: there is nothing to compare.

Errors are computed from the published, rounded forecast figures, so a
consumer can reproduce every number from the files alone.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import pandas as pd

from .config import (
    PERF_STATUS_SCHEDULED,
    PERF_STATUS_STARTED,
    PERF_STATUS_SUB,
    POSITIONS,
)
from .events import id_key
from .features import STARTER_MINUTES

FORECAST_FIELDS = ("xP", "p20", "p50", "p80", "pStart", "pPlay")


def _known(value: Any) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _actuals(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """player id -> points, played, started, off the rankings matchday table."""
    out = {}
    for _, row in table.iterrows():
        minutes = row.get("minutes")
        minutes = float(minutes) if _known(minutes) else 0.0
        status = row.get("perf_status")
        # Same reading of the feed's lineup label as `features._add_labels`.
        if _known(status) and int(status) != PERF_STATUS_SCHEDULED:
            started = int(status) == PERF_STATUS_STARTED
            played = int(status) in (PERF_STATUS_STARTED, PERF_STATUS_SUB) or minutes > 0
        else:
            started = minutes >= STARTER_MINUTES
            played = minutes > 0
        out[str(row["player_id"])] = {
            "actual": int(row["points"]),
            "played": bool(played),
            "started": bool(started),
        }
    return out


def player_rows(forecast: dict[str, Any], table: pd.DataFrame) -> list[dict[str, Any]]:
    """One row per forecast player, in the forecast's order (best xP first)."""
    actuals = _actuals(table)
    absent = {"actual": 0, "played": False, "started": False}
    rows = []
    for entry in forecast["players"]:
        result = actuals.get(str(entry["playerId"]), absent)
        xp = entry.get("xP")
        rows.append(
            {
                "playerId": entry["playerId"],
                "teamId": entry.get("teamId"),
                "position": entry.get("position"),
                **{k: entry.get(k) for k in FORECAST_FIELDS},
                **result,
                "error": round(result["actual"] - xp, 1) + 0.0 if xp is not None else None,
            }
        )
    return rows


def summarise(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """count, mean absolute error, bias (mean error) and p20..p80 coverage.

    `coverage` is over the rows that have both quantiles (the fallback
    predictor publishes none) and null when no row does.
    """
    errors = [r["error"] for r in rows if r["error"] is not None]
    banded = [r for r in rows if r.get("p20") is not None and r.get("p80") is not None]
    inside = sum(1 for r in banded if r["p20"] <= r["actual"] <= r["p80"])
    n = len(errors)
    return {
        "count": n,
        "mae": round(sum(abs(e) for e in errors) / n, 2) + 0.0 if n else None,
        "bias": round(sum(errors) / n, 2) + 0.0 if n else None,
        "coverage": round(inside / len(banded), 3) if banded else None,
    }


def scopes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The summary over everyone, and over those who played."""
    return {"all": summarise(rows), "played": summarise([r for r in rows if r["played"]])}


def _grouped(rows: list[dict[str, Any]], key: str, order: list[str]) -> dict[str, Any]:
    return {g: scopes([r for r in rows if r[key] == g]) for g in order}


def matchday_accuracy(forecast: dict[str, Any], table: pd.DataFrame) -> dict[str, Any]:
    """The body of `/v1/accuracy/matchday/{md}.json`."""
    rows = player_rows(forecast, table)
    teams = sorted({r["teamId"] for r in rows if r["teamId"] is not None}, key=id_key)
    return {
        "summary": scopes(rows),
        "byPosition": _grouped(rows, "position", list(POSITIONS.values())),
        "byTeam": _grouped(rows, "teamId", teams),
        "count": len(rows),
        "players": rows,
    }


def season_accuracy(matchdays: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """Season to date, from each matchday's `player_rows`.

    `players` is per player over every matchday he had a forecast on, played
    or not.
    """
    pooled = [r for md in sorted(matchdays) for r in matchdays[md]]
    by_player: dict[str, list[dict[str, Any]]] = {}
    for row in pooled:
        by_player.setdefault(row["playerId"], []).append(row)
    players = []
    for pid in sorted(by_player, key=id_key):
        s = summarise(by_player[pid])
        players.append({"playerId": pid, "matchdays": s["count"], "mae": s["mae"], "bias": s["bias"]})
    return {
        "summary": scopes(pooled),
        "matchdays": {md: scopes(matchdays[md]) for md in sorted(matchdays)},
        "players": players,
    }
