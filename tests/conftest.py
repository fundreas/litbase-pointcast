"""Synthetic two-team league used by the feature and model tests.

Small enough to reason about by hand, complete enough that every join in
`features.py` has something to bite on.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kickbase_xp import db, events
from kickbase_xp.config import DEFAULT_EVENTS_DIR, DEFAULT_FORECASTS_DIR, DEFAULT_SNAPSHOT_DIR

COMPETITION = "Bundesliga"
SEASON = "42"
PREV_SEASON = "34"
# Weekly matchdays from SEASON_START. Chosen so that with NOW as "today",
# matchdays 1-10 are finished and matchday 11 (2026-10-03) is still to come.
SEASON_START = datetime(2026, 7, 25, 15, 30, tzinfo=timezone.utc)
NOW = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)

TEAMS = [("1", "Alpha"), ("2", "Beta")]
# (player_id, team_id, position)
SQUAD = [
    ("p1", "1", 1),
    ("p2", "1", 2),
    ("p3", "1", 3),
    ("p4", "1", 4),
    ("p5", "2", 1),
    ("p6", "2", 2),
    ("p7", "2", 3),
    ("p8", "2", 4),
]

# Ten matchdays played, matchday 11 scheduled.
PLAYED_MATCHDAYS = 10
SCHEDULED_MATCHDAY = 11


def _kickoff(matchday: int, season_offset_days: int = 0) -> datetime:
    return SEASON_START + timedelta(days=7 * (matchday - 1) + season_offset_days)


def _perf_rows() -> list[tuple]:
    rows = []
    for season, offset in ((PREV_SEASON, -400), (SEASON, 0)):
        for md in range(1, PLAYED_MATCHDAYS + 1):
            kickoff = _kickoff(md, offset)
            home, away = ("1", "2") if md % 2 else ("2", "1")
            for pid, team, pos in SQUAD:
                # p4 is a rotation player: only appears on even matchdays, and
                # on odd ones alternates between an unused bench spot and
                # missing the squad altogether.
                appears = not (pid == "p4" and md % 2 == 1)
                minutes = 90 if appears else 0
                points = (40 + 12 * pos + 7 * md) if appears else None
                status = 5 if appears else (1 if md % 4 == 1 else 4)
                # p8 comes off the bench once, so `played` and `started` differ.
                if pid == "p8" and md == 5:
                    minutes, status = 20, 3
                rows.append(
                    (
                        pid,
                        season,
                        md,
                        f"{season}-{md}",
                        COMPETITION,
                        f"20{season}",
                        points,
                        minutes,
                        kickoff.isoformat(),
                        home,
                        away,
                        2,
                        1,
                        team,
                        status,
                        2,
                    )
                )
    # The fixture we predict.
    kickoff = _kickoff(SCHEDULED_MATCHDAY)
    for pid, team, _pos in SQUAD:
        rows.append(
            (
                pid,
                SEASON,
                SCHEDULED_MATCHDAY,
                f"{SEASON}-{SCHEDULED_MATCHDAY}",
                COMPETITION,
                f"20{SEASON}",
                None,
                None,
                kickoff.isoformat(),
                "1",
                "2",
                None,
                None,
                None,  # scheduled fixtures carry no player-team field
                0,
                0,
            )
        )
    return rows


def _mv_rows() -> list[tuple]:
    base_day = (SEASON_START.date() - datetime(1970, 1, 1).date()).days
    rows = []
    for pid, _team, pos in SQUAD:
        for d in range(-60, 90):
            rows.append((pid, base_day + d, 1_000_000.0 * pos * (1 + d / 500.0)))
    return rows


def _state(root: Path) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in root.rglob("*")} if root.exists() else {}


@pytest.fixture(autouse=True)
def _guard_the_real_archive():
    """Fail any test that writes into the repository's committed archives.

    `data/snapshots/`, `data/events/` and `data/forecasts/` are real, committed data. Several
    entry points default to them, so a test that forgets to pass
    `snapshot_dir=tmp_path/...` will silently write fake players into them --
    which is exactly how `p1` and `p2` once ended up in a released snapshot.
    """
    roots = [Path(DEFAULT_SNAPSHOT_DIR), Path(DEFAULT_EVENTS_DIR), Path(DEFAULT_FORECASTS_DIR)]
    before = [_state(r) for r in roots]
    yield
    for root, earlier in zip(roots, before):
        assert _state(root) == earlier, (
            f"test touched the committed archive at {root}; "
            "pass an explicit snapshot_dir / events_dir under tmp_path"
        )


def ev(ei, eti, p=0, mt=0, **extra) -> dict:
    """One raw `playercenter` entry."""
    return {"ei": str(ei), "eti": eti, "p": p, "mt": mt, **extra}


def player_center(pid, team, match, events_, *, points=None, mst=2) -> dict:
    """A `playercenter` response. `points=None` leaves `p` out, as Kickbase does."""
    out = {"i": str(pid), "tid": str(team), "mi": int(match), "mst": mst, "events": events_}
    if points is not None:
        out["p"] = points
    return out


def starter(pid, team, match, scoring_, *, off=None):
    """Started; `scoring_` is a list of (eti, p, mt); `off` the minute he came off."""
    entries = [ev(f"{pid}00", 0), ev(f"{pid}01", -8), ev(f"{pid}99", -12, mt=94, ke=13)]
    if off is not None:
        entries.append(ev(f"{pid}50", -2, mt=off, ke=9))
    entries += [ev(f"{pid}1{i:02d}", eti, p, mt) for i, (eti, p, mt) in enumerate(scoring_)]
    return player_center(pid, team, match, entries, points=sum(p for _, p, _ in scoring_) or None)


SEASON_EVENTS = {
    # matchday -> (final, [playercenter payloads])
    1: (True, [
        starter(101, 1, 501, [(4012, 1, 10), (4012, 1, 20), (4288, 90, 33)]),
        starter(102, 2, 501, [(4240, -1, 5)], off=70),
    ]),
    2: (False, [
        starter(101, 1, 502, [(4006, 10, 3)]),
    ]),
}


def write_events_store(root: Path, season: str) -> Path:
    """A small committed events store, as the fetch step leaves it."""
    manifest = {}
    for md, (final, payloads) in SEASON_EVENTS.items():
        events.write_matchday(root, season, md, [events.player_match(p) for p in payloads])
        manifest[md] = {"final": final, "lastKickoff": "2026-08-30T17:30:00Z"}
    events.write_manifest(root, season, manifest)
    return root


@pytest.fixture
def conn(tmp_path) -> sqlite3.Connection:
    connection = seeded_connection(tmp_path / "test.sqlite")
    yield connection
    connection.close()


def seeded_connection(path: Path) -> sqlite3.Connection:
    """The synthetic league, for fixtures with a wider scope than `conn`."""
    connection = db.connect(path)
    now = NOW.isoformat()
    db.upsert_teams(connection, [(tid, name, now) for tid, name in TEAMS])
    db.upsert_players(
        connection,
        [
            (pid, "First", f"Last{pid}", team, pos, 0, 1_000_000 * pos, 100, 1000, 3, now)
            for pid, team, pos in SQUAD
        ],
    )
    db.upsert_performances(connection, _perf_rows())
    db.upsert_market_values(connection, _mv_rows())
    connection.commit()
    return connection
