"""Accuracy figures against a fixture small enough to compute by hand."""

from __future__ import annotations

import pandas as pd

from kickbase_xp import accuracy


def _entry(pid, team, position, xp, p20, p80):
    return {"playerId": pid, "teamId": team, "position": position, "xP": xp,
            "p20": p20, "p50": None, "p80": p80, "pStart": 0.5, "pPlay": 0.8}


FORECAST = {
    "players": [
        _entry("a", "1", "GK", 50.0, 20.0, 80.0),
        _entry("b", "1", "DEF", 100.5, 40.0, 150.0),
        _entry("c", "2", "DEF", 10.0, 0.0, 25.0),
        # No quantiles, as under the fallback predictor.
        _entry("d", "2", "FWD", 29.9, None, None),
    ]
}
# What /v1/rankings is built from. `c` took no part and has no row; `z`
# scored but was never forecast.
ACTUAL = pd.DataFrame(
    [
        {"player_id": "a", "points": 70, "minutes": 90, "perf_status": 5},
        {"player_id": "b", "points": 30, "minutes": 20, "perf_status": 3},
        {"player_id": "d", "points": 44, "minutes": 90, "perf_status": None},
        {"player_id": "z", "points": 99, "minutes": 90, "perf_status": 5},
    ]
)


def test_player_rows():
    rows = {r["playerId"]: r for r in accuracy.player_rows(FORECAST, ACTUAL)}
    assert set(rows) == {"a", "b", "c", "d"}
    assert (rows["a"]["actual"], rows["a"]["played"], rows["a"]["started"]) == (70, True, True)
    assert rows["a"]["error"] == 20.0
    # Came off the bench.
    assert (rows["b"]["played"], rows["b"]["started"], rows["b"]["error"]) == (True, False, -70.5)
    # No part in the matchday: zero points, and the forecast is still judged.
    assert (rows["c"]["actual"], rows["c"]["played"], rows["c"]["error"]) == (0, False, -10.0)
    # No lineup label: 90 minutes count as a start.
    assert (rows["d"]["started"], rows["d"]["error"]) == (True, 14.1)
    assert rows["b"]["xP"] == 100.5 and rows["b"]["p80"] == 150.0 and rows["b"]["pPlay"] == 0.8


def test_matchday_summaries_match_the_hand_computed_values():
    result = accuracy.matchday_accuracy(FORECAST, ACTUAL)
    assert result["count"] == 4
    # |20| + |-70.5| + |-10| + |14.1| = 114.6 over 4; 20 - 70.5 - 10 + 14.1 = -46.4.
    # a (70 in 20..80) and c (0 in 0..25) are inside, b (30 < 40) is not, d has no band.
    assert result["summary"]["all"] == {"count": 4, "mae": 28.65, "bias": -11.6, "coverage": 0.667}
    # Without c: 104.6 / 3 and -36.4 / 3; of a and b one is inside.
    assert result["summary"]["played"] == {
        "count": 3, "mae": 34.87, "bias": -12.13, "coverage": 0.5,
    }
    assert result["byPosition"]["DEF"]["all"] == {
        "count": 2, "mae": 40.25, "bias": -40.25, "coverage": 0.5,
    }
    assert result["byPosition"]["MID"]["all"] == {
        "count": 0, "mae": None, "bias": None, "coverage": None,
    }
    assert list(result["byTeam"]) == ["1", "2"]
    assert result["byTeam"]["2"]["all"] == {"count": 2, "mae": 12.05, "bias": 2.05, "coverage": 1.0}
    assert result["byTeam"]["2"]["played"] == {
        "count": 1, "mae": 14.1, "bias": 14.1, "coverage": None,
    }


def test_season_pools_matchdays_and_players():
    md1 = accuracy.player_rows(FORECAST, ACTUAL)
    md2 = accuracy.player_rows(
        {"players": [_entry("a", "1", "GK", 60.0, 20.0, 80.0)]},
        pd.DataFrame([{"player_id": "a", "points": 50, "minutes": 90, "perf_status": 5}]),
    )
    season = accuracy.season_accuracy({2: md2, 1: md1})
    assert list(season["matchdays"]) == [1, 2]
    assert season["matchdays"][2]["all"] == {"count": 1, "mae": 10.0, "bias": -10.0, "coverage": 1.0}
    # 114.6 + 10 over 5 rows; -46.4 - 10 over 5; inside: a, c, a of four banded rows.
    assert season["summary"]["all"] == {"count": 5, "mae": 24.92, "bias": -11.28, "coverage": 0.75}
    players = {p["playerId"]: p for p in season["players"]}
    assert players["a"] == {"playerId": "a", "matchdays": 2, "mae": 15.0, "bias": 5.0}
    assert players["c"] == {"playerId": "c", "matchdays": 1, "mae": 10.0, "bias": -10.0}
