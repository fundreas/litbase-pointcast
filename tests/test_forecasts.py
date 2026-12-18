"""The freeze rule: a matchday's forecast stops changing at its first kickoff."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from kickbase_xp import events, forecasts
from kickbase_xp.publish import API_VERSION, publish
from kickbase_xp.rankings import build_rankings

from .conftest import (
    NOW,
    SCHEDULED_MATCHDAY,
    SEASON,
    SEASON_START,
    seeded_connection,
    write_events_store,
)

MD = SCHEDULED_MATCHDAY
KICKOFF = SEASON_START + timedelta(days=7 * (MD - 1))
TRAIN = {"max_seasons": None, "auto_select": False}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def store(tmp_path):
    return tmp_path / "forecasts"


@pytest.fixture
def running(conn):
    """Matchday 11 as a two-day matchday: Beta's fixture is a day after Alpha's.

    So an hour after the first kickoff the matchday has started but is still
    the current one, as on a real Friday night.
    """
    return _make_two_day(conn)


def _resolve(conn, store, now, **kwargs):
    """A run that begins and ends at `now`, unless it is given another `clock`."""
    kwargs.setdefault("clock", lambda: now)
    return forecasts.resolve(conn, store, now=now, **TRAIN, **kwargs)


def _make_two_day(conn):
    conn.execute(
        "UPDATE performances SET kickoff = ?, match_id = ? "
        "WHERE season_id = ? AND matchday = ? AND player_id IN ('p5', 'p6', 'p7', 'p8')",
        ((KICKOFF + timedelta(days=1)).isoformat(), f"{SEASON}-{MD}b", SEASON, MD),
    )
    conn.commit()
    return conn


def _no_training(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a started matchday must not be re-forecast")

    monkeypatch.setattr(forecasts, "run_training", refuse)


def test_a_run_before_kickoff_overwrites_the_stored_forecast(conn, store):
    first = _resolve(conn, store, NOW)
    path = forecasts.forecast_path(store, SEASON, MD)
    assert first.source == "trained" and first.forecast["matchday"] == MD
    assert _load(path) == first.forecast
    assert first.forecast["firstKickoff"] == "2026-10-03T15:30:00Z"
    assert first.forecast["backfilled"] is False

    later = NOW + timedelta(hours=3)
    second = _resolve(conn, store, later)
    assert second.source == "trained"
    assert _load(path)["generatedAt"] == "2026-10-01T15:00:00Z" != first.forecast["generatedAt"]


def test_a_run_after_first_kickoff_leaves_it_byte_identical(running, store, monkeypatch):
    _resolve(running, store, NOW)
    path = forecasts.forecast_path(store, SEASON, MD)
    before = path.read_bytes()

    _no_training(monkeypatch)
    after = _resolve(running, store, KICKOFF + timedelta(hours=1))
    # Still the current matchday: Beta has not kicked off.
    assert after.forecast["matchday"] == MD and after.source == "frozen"
    assert path.read_bytes() == before
    # Frozen for everyone, Beta's players included.
    assert {p["teamId"] for p in after.forecast["players"]} == {"1", "2"}
    assert after.forecast == json.loads(before)


def test_the_first_kickoff_itself_already_counts_as_started(running, store, monkeypatch):
    _resolve(running, store, KICKOFF - timedelta(seconds=1))
    _no_training(monkeypatch)
    assert _resolve(running, store, KICKOFF).source == "frozen"


def test_a_run_that_straddles_kickoff_leaves_it_alone(conn, store):
    _resolve(conn, store, NOW)
    path = forecasts.forecast_path(store, SEASON, MD)
    before = path.read_bytes()

    # Began a minute before kickoff, finished training a minute after it.
    straddling = _resolve(
        conn,
        store,
        KICKOFF - timedelta(minutes=1),
        clock=lambda: KICKOFF + timedelta(minutes=1),
    )
    assert straddling.source == "straddled"
    assert path.read_bytes() == before
    assert straddling.forecast == json.loads(before)


def test_an_explicit_matchday_needs_the_force_flag_to_replace_a_frozen_file(conn, store):
    _resolve(conn, store, NOW)
    path = forecasts.forecast_path(store, SEASON, MD)
    before = path.read_bytes()
    after_kickoff = KICKOFF + timedelta(hours=1)

    kept = _resolve(conn, store, after_kickoff, matchday=MD)
    assert kept.source == "frozen" and path.read_bytes() == before

    forced = _resolve(conn, store, after_kickoff, matchday=MD, overwrite_frozen=True)
    assert forced.source == "reconstructed"
    assert _load(path)["backfilled"] is True
    assert _load(path)["generatedAt"] == "2026-10-03T16:30:00Z"


def test_a_started_matchday_with_nothing_stored_is_reconstructed(running, store):
    resolved = _resolve(running, store, KICKOFF + timedelta(hours=1))
    assert resolved.source == "reconstructed"
    assert resolved.forecast["backfilled"] is True
    assert resolved.forecast["firstKickoff"] == "2026-10-03T15:30:00Z"
    assert _load(forecasts.forecast_path(store, SEASON, MD)) == resolved.forecast


def test_a_reconstruction_sees_the_status_archived_before_kickoff(conn, store):
    # Today p2 is fit; the day before matchday 10 he was injured.
    conn.execute(
        "INSERT INTO status_snapshots (snapshot_date, player_id, status, market_value) "
        "VALUES ('2026-09-25', 'p2', 1, 7)"
    )
    conn.commit()
    forecasts.backfill(conn, store, now=NOW, matchday=10, **TRAIN)
    players = {p["playerId"]: p for p in forecasts.load(store, SEASON, 10)["players"]}
    assert (players["p2"]["status"], players["p2"]["marketValue"]) == ("injured", 7)
    assert players["p2"]["pPlay"] < players["p2"]["pPlayRaw"]
    # Not in that snapshot: unknown, not today's value.
    assert (players["p3"]["status"], players["p3"]["marketValue"]) == ("unknown", None)


def test_backfill_recreates_past_matchdays_and_keeps_served_forecasts(conn, store):
    # As it was around matchday 3: its forecast was served, 1 and 2 predate the store.
    kickoff_3 = SEASON_START + timedelta(days=14)
    _resolve(conn, store, kickoff_3 - timedelta(days=1), matchday=3)
    served = forecasts.forecast_path(store, SEASON, 3).read_bytes()

    now = kickoff_3 + timedelta(hours=1)
    done = forecasts.backfill(conn, store, now=now, **TRAIN)
    assert done == [(1, "reconstructed"), (2, "reconstructed"), (3, "kept")]
    assert forecasts.forecast_path(store, SEASON, 3).read_bytes() == served
    md2 = forecasts.load(store, SEASON, 2)
    assert md2["backfilled"] is True and md2["firstKickoff"] == "2026-08-01T15:30:00Z"
    assert all(p["matchday"] == 2 for p in md2["players"])

    # Re-running recreates its own files and still keeps the served one.
    assert forecasts.backfill(conn, store, now=now, matchday=2, **TRAIN) == [(2, "reconstructed")]
    assert forecasts.backfill(conn, store, now=now, matchday=3, **TRAIN) == [(3, "kept")]
    with pytest.raises(ValueError):
        forecasts.backfill(conn, store, now=now, matchday=4, **TRAIN)


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """Matchdays 1-2 backfilled, 11 forecast and then kicked off; one publish."""
    tmp = tmp_path_factory.mktemp("frozen")
    conn = _make_two_day(seeded_connection(tmp / "test.sqlite"))
    store = tmp / "forecasts"
    for md in (1, 2):
        forecasts.backfill(conn, store, now=NOW, matchday=md, **TRAIN)
    _resolve(conn, store, NOW)
    now = KICKOFF + timedelta(hours=1)
    resolved = _resolve(conn, store, now)
    out = tmp / "site"
    publish(
        None,
        out,
        forecast=resolved.forecast,
        history=forecasts.load_season(store, SEASON),
        rankings=build_rankings(conn, SEASON, now=now),
        # Matchday 1 is final here, matchday 2 is not.
        events=events.load_season(write_events_store(tmp / "events", SEASON), SEASON),
        now=now,
    )
    conn.close()
    return out / API_VERSION, store


@pytest.fixture
def site(published):
    return published[0]


def test_past_matchdays_stay_published(published):
    site, store = published
    for md in (1, 2, MD):
        stored = forecasts.load(store, SEASON, md)
        payload = _load(site / "matchday" / f"{md}.json")
        assert payload["players"] == stored["players"]
        assert payload["generatedAt"] == stored["generatedAt"]
        assert payload["frozen"] is True
        assert payload["firstKickoff"] == stored["firstKickoff"]
        assert payload["backfilled"] is (md != MD)
        for team in ("1", "2"):
            assert _load(site / "lineups" / str(md) / f"{team}.json") == next(
                t for t in stored["lineups"]["teams"] if t["teamId"] == team
            )


def test_the_running_matchday_is_served_frozen_everywhere(published):
    site, store = published
    stored = forecasts.load(store, SEASON, MD)
    current = _load(site / "matchday" / "current.json")
    assert current == _load(site / "matchday" / f"{MD}.json")
    assert current["frozen"] is True and current["generatedAt"] == "2026-10-01T12:00:00Z"
    assert _load(site / "lineups" / "index.json") == stored["lineups"]["index"]
    assert _load(site / "lineups" / "current" / "2.json")["generatedAt"] == "2026-10-01T12:00:00Z"
    player = _load(site / "players" / "p5.json")
    entry = next(p for p in stored["players"] if p["playerId"] == "p5")
    assert {k: player[k] for k in entry} == entry
    assert player["features"] == stored["features"]["p5"]


def test_the_index_lists_matchdays_and_their_frozen_state(site):
    index = _load(site / "index.json")
    assert index["matchday"] == MD and index["frozen"] is True
    # The site was rebuilt now; the forecast is older.
    assert index["generatedAt"] == "2026-10-03T16:30:00Z"
    assert index["forecastGeneratedAt"] == "2026-10-01T12:00:00Z"
    assert [(m["matchday"], m["frozen"], m["backfilled"]) for m in index["matchdays"]] == [
        (1, True, True), (2, True, True), (MD, True, False),
    ]
    assert index["endpoints"]["accuracy"] == f"/{API_VERSION}/accuracy/index.json"


def test_a_forecast_before_kickoff_is_published_unfrozen(conn, store, tmp_path):
    resolved = _resolve(conn, store, NOW)
    out = tmp_path / "site"
    publish(None, out, forecast=resolved.forecast, now=NOW)
    payload = _load(out / API_VERSION / "matchday" / "current.json")
    assert payload["frozen"] is False and payload["firstKickoff"] == "2026-10-03T15:30:00Z"


def test_accuracy_appears_only_for_final_matchdays(site):
    root = site / "accuracy"
    # 1: frozen and final. 2: events not final. 11: still being played.
    assert sorted(p.name for p in (root / "matchday").iterdir()) == ["1.json"]
    index = _load(root / "index.json")
    assert index["latestMatchday"] == 1
    assert [m["matchday"] for m in index["matchdays"]] == [1]
    assert index["matchdays"][0]["backfilled"] is True


def test_accuracy_actuals_agree_with_the_rankings(site):
    md1 = _load(site / "accuracy" / "matchday" / "1.json")
    ranking = {e["playerId"]: e["points"]
               for e in _load(site / "rankings" / "matchday" / "1.json")["overall"]}
    forecast = {p["playerId"]: p for p in _load(site / "matchday" / "1.json")["players"]}
    assert md1["backfilled"] is True and md1["count"] == len(forecast) == 8
    for row in md1["players"]:
        # p4 sat matchday 1 out: no ranking entry, zero points.
        assert row["actual"] == ranking.get(row["playerId"], 0)
        assert row["played"] is (row["playerId"] != "p4")
        assert row["xP"] == forecast[row["playerId"]]["xP"]
        assert row["error"] == pytest.approx(row["actual"] - row["xP"], abs=0.051)
    assert md1["summary"]["all"]["count"] == 8 and md1["summary"]["played"]["count"] == 7
    assert _load(site / "accuracy" / "index.json")["summary"] == md1["summary"]
