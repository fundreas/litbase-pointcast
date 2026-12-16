"""Per-player match events: the two rules, the flags, the store and the fetch step."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

from kickbase_xp import events
from kickbase_xp.api import KickbaseError
from kickbase_xp.events import (
    Event,
    FinishedMatchday,
    PlayerMatch,
    drop_reversals,
    is_final,
    player_match,
    summarise,
)
from kickbase_xp.publish import events_payload

from .conftest import ev, player_center, starter

SEASON = "42"


def _events(*raw) -> list[Event]:
    return [events.parse_event(r) for r in raw]


# ------------------------------------------------------------- rule 1


def test_a_reversal_pair_is_dropped():
    kept = drop_reversals(_events(ev(1, 4342, 15, 64), ev(2, 4342, -15, 64, cei="1"),
                                  ev(3, 4012, 1, 66)))
    assert [e.ei for e in kept] == ["3"]


def test_a_pair_that_does_not_net_to_zero_is_kept_whole():
    kept = drop_reversals(_events(ev(1, 4246, 5, 62), ev(2, 4246, -3, 62, cei="1")))
    assert [e.ei for e in kept] == ["1", "2"]


def test_a_reference_to_a_missing_entry_is_kept():
    kept = drop_reversals(_events(ev(2, 4246, -5, 62, cei="1")))
    assert [e.ei for e in kept] == ["2"]


def test_award_withdrawal_and_restoration_keeps_the_restoration():
    """Seen live: A (+3), B (-3, cancels A), C (+3, cancels B).

    Each entry pairs once, in creation order, so B goes with A and C stays:
    the player keeps the 3 points Kickbase's own total gives him.
    """
    raw = [ev(1, 4132, 3, 82), ev(2, 4132, -3, 82, cei="1"), ev(3, 4132, 3, 82, cei="2")]
    kept = drop_reversals(_events(*raw))
    assert [e.ei for e in kept] == ["3"]
    assert summarise(player_match(player_center(7, 1, 1, raw, points=3))).events == {4132: (1, 3)}


def test_a_four_step_chain_cancels_out():
    raw = [ev(1, 4150, 1, 28), ev(2, 4150, -1, 28, cei="1"),
           ev(3, 4150, 1, 28, cei="2"), ev(4, 4150, -1, 28, cei="3")]
    assert drop_reversals(_events(*raw)) == []


def test_pairing_follows_creation_order_not_list_order():
    """Kickbase lists entries newest first; the result must not depend on that."""
    raw = [ev(1, 4132, 3, 82), ev(2, 4132, -3, 82, cei="1"), ev(3, 4132, 3, 82, cei="2")]
    assert [e.ei for e in drop_reversals(_events(*reversed(raw)))] == ["3"]


def test_kept_points_always_add_up_to_the_players_total():
    raw = [ev(0, 0), ev(1, -8), ev(10, 4342, 15, 64), ev(11, 4342, -15, 64, cei="10"),
           ev(12, 4342, 15, 51), ev(13, 4246, 5, 62), ev(14, 4246, -5, 62, cei="13"),
           ev(15, 4240, -1, 3), ev(16, 4240, -1, 9), ev(17, 4249, 5, 70),
           ev(18, 4249, -2, 70, cei="17")]
    pm = player_match(player_center(1, 1, 1, raw, points=sum(r["p"] for r in raw)))
    s = summarise(pm)
    assert sum(points for _, points in s.events.values()) == pm.points
    assert s.events == {4240: (2, -2), 4249: (2, 3), 4342: (1, 15)}


# ------------------------------------------------------------- rule 2


def test_zero_point_entries_are_not_counted():
    raw = [ev(1, -9, ke=10), ev(2, -8), ev(3, 0), ev(4, -20, ke=26, mt=45),
           ev(5, 4500, 0, 30), ev(6, 4012, 1, 31)]
    s = summarise(player_match(player_center(1, 1, 1, raw, points=1)))
    assert s.events == {4012: (1, 1)}


# ------------------------------------------------------------- structural flags


def test_a_starter_on_at_full_time():
    s = summarise(player_match(starter(1, 1, 1, [(4012, 1, 10)])))
    assert (s.on_pitch, s.started, s.came_on, s.left_at, s.minutes) == (True, True, False, None, 94)


def test_a_starter_without_the_started_flag_is_still_a_starter():
    """Seen live: Díaz started but has no `-8`, only stepping on at minute 0."""
    raw = [ev(1, 0, mt=0), ev(2, -12, ke=13, mt=95), ev(3, 4288, 90, 91, ke=1)]
    s = summarise(player_match(player_center(1, 1, 1, raw, points=90)))
    assert s.started and not s.came_on and s.minutes == 95


def test_stepping_on_late_without_flags_is_coming_on():
    """Seen live: only an `eti 0` at minute 72, no `-1`, no bench entry."""
    raw = [ev(1, 0, mt=72), ev(2, -12, ke=13, mt=92), ev(3, 4012, 1, 80)]
    s = summarise(player_match(player_center(1, 1, 1, raw, points=1)))
    assert (s.started, s.came_on, s.minutes) == (False, True, 20)


def test_a_starters_second_half_marker_does_not_make_him_a_substitute():
    raw = [ev(1, 0, mt=0), ev(2, -8), ev(3, 0, mt=45), ev(4, -12, ke=13, mt=94)]
    s = summarise(player_match(player_center(1, 1, 1, raw)))
    assert s.started and not s.came_on and s.minutes == 94


def test_a_substitute_who_came_on():
    raw = [ev(1, -7), ev(2, -1, ke=8, mt=60), ev(3, 0, mt=60), ev(4, -12, ke=13, mt=95),
           ev(5, 4306, 35, 81, ke=3)]
    s = summarise(player_match(player_center(1, 1, 1, raw, points=35)))
    assert (s.started, s.came_on, s.left_at, s.minutes) == (False, True, None, 35)


def test_an_unused_substitute_was_not_on_the_pitch():
    raw = [ev(1, -9, ke=10), ev(2, -7), ev(3, -12, ke=13, mt=95)]
    s = summarise(player_match(player_center(1, 1, 1, raw)))
    assert not s.on_pitch and not s.started and not s.came_on
    assert s.minutes is None and s.events == {}


def test_substituted_off():
    s = summarise(player_match(starter(1, 1, 1, [(4012, 1, 10)], off=83)))
    assert s.left_at == 83 and s.minutes == 83


def test_sent_off():
    raw = [ev(1, -8), ev(2, 0), ev(3, 4183, -100, 70, ke=6), ev(4, -12, ke=13, mt=94)]
    s = summarise(player_match(player_center(1, 1, 1, raw, points=-100)))
    assert s.left_at == 70 and s.minutes == 70
    assert s.events == {4183: (1, -100)}


def test_a_card_withdrawn_by_var_does_not_end_his_match():
    raw = [ev(1, -8), ev(2, 0), ev(3, 4183, -100, 70, ke=6),
           ev(4, 4183, 100, 72, ke=6, cei="3"), ev(5, -12, ke=13, mt=94)]
    s = summarise(player_match(player_center(1, 1, 1, raw)))
    assert s.left_at is None and s.events == {}


def test_a_card_after_being_substituted_does_not_move_the_exit():
    raw = [ev(1, -8), ev(2, 0), ev(3, -2, ke=9, mt=60), ev(4, 4183, -100, 80, ke=6),
           ev(5, -12, ke=13, mt=94)]
    assert summarise(player_match(player_center(1, 1, 1, raw))).left_at == 60


def test_a_substitute_who_was_subbed_off_again():
    raw = [ev(1, -7), ev(2, -1, ke=8, mt=46), ev(3, 0, mt=46), ev(4, -2, ke=9, mt=80),
           ev(5, -12, ke=13, mt=94)]
    s = summarise(player_match(player_center(1, 1, 1, raw)))
    assert (s.came_on, s.left_at, s.minutes) == (True, 80, 34)


# ------------------------------------------------------------- final / not final

KICKOFF = datetime(2026, 12, 13, 16, 30, tzinfo=timezone.utc)


def test_final_thirty_hours_after_the_last_kickoff():
    assert not is_final(KICKOFF, KICKOFF + timedelta(hours=3))
    assert not is_final(KICKOFF, KICKOFF + timedelta(hours=30) - timedelta(seconds=1))
    assert is_final(KICKOFF, KICKOFF + timedelta(hours=30))


def _md(day, *, st=2, kickoff=KICKOFF):
    return {"day": day, "it": [
        {"mi": f"{day}1", "day": day, "dt": (kickoff - timedelta(days=1)).isoformat(), "st": 2},
        {"mi": f"{day}2", "day": day, "dt": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "st": st},
    ]}


def test_only_matchdays_with_every_fixture_finished_count():
    payload = {"it": [_md(1), _md(2, st=1), _md(3, st=0), {"day": 4, "it": []}]}
    finished = events.finished_matchdays(payload)
    assert [m.matchday for m in finished] == [1]
    assert finished[0].last_kickoff == KICKOFF
    assert finished[0].match_ids == ("11", "12")


def _fm(day):
    return FinishedMatchday(day, (f"{day}1",), KICKOFF)


def test_plan_skips_final_refreshes_open_and_caps_the_backfill_oldest_first():
    finished = [_fm(d) for d in range(1, 8)]
    manifest = {1: {"final": True}, 2: {"final": True}, 6: {"final": False}}
    todo = [m.matchday for m in events.plan(finished, manifest, max_backfill=2)]
    # 6 is in its correction window: fetched even though the cap is used up.
    assert todo == [3, 4, 6]
    assert [m.matchday for m in events.plan(finished, manifest, max_backfill=0)] == [6]
    assert [m.matchday for m in events.plan(finished, manifest, max_backfill=None)] == [3, 4, 5, 6, 7]


# ------------------------------------------------------------- store


def test_store_round_trip_publishes_identically(tmp_path):
    """Write, load, publish: the same output as publishing what was fetched."""
    fetched = [
        player_match(starter(101, 1, 501, [(4012, 1, 10), (4288, 90, 33)])),
        player_match(player_center(103, 2, 501, [ev(1, -7), ev(2, -1, ke=8, mt=60),
                                                  ev(3, 0, mt=60), ev(4, 4306, 35, 81, ke=3),
                                                  ev(5, 4306, -35, 81, cei="4")])),
        player_match(starter(9, 2, 501, [(4240, -1, 5)], off=70)),
    ]
    events.write_matchday(tmp_path, SEASON, 3, fetched)
    events.write_manifest(tmp_path, SEASON, {3: {"final": True}})
    loaded = events.load_season(tmp_path, SEASON)

    direct = events.MatchdayEvents(SEASON, 3, True, fetched)
    stamp = "2026-12-16T22:30:00Z"
    assert events_payload(loaded[0], stamp) == events_payload(direct, stamp)
    assert [p.events for p in loaded[0].players] == [
        p.events for p in sorted(fetched, key=lambda p: events.id_key(p.player_id))
    ]


def test_missing_points_survive_the_round_trip(tmp_path):
    pm = player_match(player_center(5, 1, 1, [ev(1, -8), ev(2, 0)]))
    assert pm.points is None
    events.write_matchday(tmp_path, SEASON, 1, [pm])
    assert events.load_matchday(tmp_path, SEASON, 1)[0].points is None


def test_writing_the_same_matchday_twice_is_byte_identical(tmp_path):
    players = [player_match(starter(101, 1, 501, [(4012, 1, 10)]))]
    assert events.write_matchday(tmp_path, SEASON, 1, players)
    first = events.matchday_path(tmp_path, SEASON, 1).read_bytes()
    time.sleep(1.1)  # a different wall clock must not leak into the gzip header
    assert not events.write_matchday(tmp_path, SEASON, 1, list(reversed(players)))
    assert events.matchday_path(tmp_path, SEASON, 1).read_bytes() == first


def test_a_correction_changes_the_file(tmp_path):
    before = [player_match(starter(101, 1, 501, [(4012, 1, 10)]))]
    after = [player_match(starter(101, 1, 501, [(4012, 1, 10), (4270, 10, 95)]))]
    events.write_matchday(tmp_path, SEASON, 1, before)
    assert events.write_matchday(tmp_path, SEASON, 1, after)


def test_the_manifest_only_changes_when_state_does(tmp_path):
    assert events.write_manifest(tmp_path, SEASON, {1: {"final": False}})
    assert not events.write_manifest(tmp_path, SEASON, {1: {"final": False}})
    assert events.write_manifest(tmp_path, SEASON, {1: {"final": True}})
    assert events.load_manifest(tmp_path, SEASON) == {1: {"final": True}}


def test_no_store_is_an_empty_season(tmp_path):
    assert events.load_season(tmp_path / "nope", SEASON) == []
    assert events.load_season(None, SEASON) == []


# ------------------------------------------------------------- fetch step


class FakeClient:
    """Two fixtures on matchday 1, one still scheduled on matchday 2."""

    def __init__(self, *, fail_on=None):
        self.calls: list[str] = []
        self.fail_on = fail_on
        self.extra_points = 0

    def match_details(self, match_id):
        self.calls.append(f"details:{match_id}")
        return {
            "501": {"mst": 2, "t1lp": [{"i": 101}], "t1nlp": [{"i": 104}],
                    "t2lp": [{"i": 102}], "t2nlp": [{"i": 103}]},
            "502": {"mst": 2, "t1lp": [{"i": 105}], "t2lp": [{"i": 106}]},
        }[match_id]

    def player_center(self, player_id, day_number):
        self.calls.append(f"pc:{player_id}:{day_number}")
        if player_id == self.fail_on:
            raise KickbaseError("429 for playercenter")
        return {
            "101": starter(101, 1, 501, [(4012, 1, 10), (4270, 10 + self.extra_points, 95)]),
            "102": starter(102, 2, 501, [(4240, -1, 5)], off=70),
            # came on, and has since left the league: only details knows him
            "103": player_center(103, 2, 501, [ev(1, -7), ev(2, -1, ke=8, mt=70),
                                               ev(3, 0, mt=70), ev(4, 4012, 1, 80)], points=1),
            # unused substitute
            "104": player_center(104, 1, 501, [ev(1, -7), ev(2, -12, ke=13, mt=94)]),
            "105": starter(105, 3, 502, [(4012, 1, 3)]),
            # changed clubs since: answered with his new club's fixture
            "106": starter(106, 5, 599, [(4012, 1, 3)]),
        }[player_id]


def _payload():
    return {"day": 2, "it": [
        {"day": 1, "it": [
            {"mi": "501", "dt": "2026-12-12T14:30:00Z", "st": 2},
            {"mi": "502", "dt": "2026-12-13T16:30:00Z", "st": 2},
        ]},
        {"day": 2, "it": [{"mi": "503", "dt": "2026-12-19T14:30:00Z", "st": 0}]},
    ]}


def test_fetch_keeps_everyone_on_the_pitch_and_nobody_else(tmp_path):
    client = FakeClient()
    result = events.fetch_events(client, SEASON, _payload(), tmp_path,
                                 now=datetime(2026, 12, 14, 22, 20, tzinfo=timezone.utc))
    assert result == {"fetched": [1], "changed": [1], "final": [], "failed": None}
    # matchday 2 is not played: nothing asked for it
    assert not any(c.endswith(":2") or c == "details:503" for c in client.calls)
    players = {p.player_id for p in events.load_matchday(tmp_path, SEASON, 1)}
    assert players == {"101", "102", "103", "105"}
    manifest = events.load_manifest(tmp_path, SEASON)
    assert manifest == {1: {"final": False, "lastKickoff": "2026-12-13T16:30:00Z"}}


def test_an_open_matchday_is_refetched_until_final_then_never_again(tmp_path):
    client = FakeClient()
    # The night of the last kickoff (16:30), then the next three nights.
    night = datetime(2026, 12, 13, 22, 20, tzinfo=timezone.utc)
    events.fetch_events(client, SEASON, _payload(), tmp_path, now=night)

    # Next night (29h50m after kickoff, still open): a points correction arrives and is picked up.
    client.extra_points = 5
    r2 = events.fetch_events(client, SEASON, _payload(), tmp_path, now=night + timedelta(days=1))
    assert r2["changed"] == [1] and r2["final"] == []

    # Unchanged the night after: fetched, but the file is not rewritten.
    r3 = events.fetch_events(client, SEASON, _payload(), tmp_path, now=night + timedelta(days=2))
    assert r3["fetched"] == [1] and r3["changed"] == [] and r3["final"] == [1]

    calls = len(client.calls)
    r4 = events.fetch_events(client, SEASON, _payload(), tmp_path, now=night + timedelta(days=3))
    assert r4["fetched"] == [] and len(client.calls) == calls


def test_a_transfer_inside_the_correction_window_keeps_the_stored_entries(tmp_path):
    """Fetched before his move, he stays; only a backfill after it misses him."""
    night = datetime(2026, 12, 14, 22, 20, tzinfo=timezone.utc)
    events.fetch_events(FakeClient(), SEASON, _payload(), tmp_path, now=night)

    class Moved(FakeClient):
        def player_center(self, player_id, day_number):
            if player_id == "102":
                return starter(102, 9, 777, [(4012, 1, 3)])
            return super().player_center(player_id, day_number)

    result = events.fetch_events(Moved(), SEASON, _payload(), tmp_path,
                                 now=night + timedelta(days=1))
    assert result["changed"] == []
    players = {p.player_id: p for p in events.load_matchday(tmp_path, SEASON, 1)}
    assert players["102"].team_id == "2" and players["102"].match_id == "501"


def test_a_failed_matchday_leaves_no_partial_file(tmp_path):
    result = events.fetch_events(FakeClient(fail_on="102"), SEASON, _payload(), tmp_path)
    assert result["failed"] == 1 and result["fetched"] == []
    assert not events.matchday_path(tmp_path, SEASON, 1).exists()
    assert events.load_manifest(tmp_path, SEASON) == {}


def test_a_fixture_without_lineups_fails_the_matchday(tmp_path):
    class NoLineups(FakeClient):
        def match_details(self, match_id):
            return {"mst": 2}

    result = events.fetch_events(NoLineups(), SEASON, _payload(), tmp_path)
    assert result["failed"] == 1


# ------------------------------------------------------------- published shape


def test_published_matchday_shape():
    md = events.MatchdayEvents(SEASON, 1, False, [
        player_match(starter(101, 1, 501, [(4012, 1, 10), (4012, 1, 20), (4288, 90, 33)])),
        player_match(player_center(104, 1, 501, [ev(1, -7)])),  # never on: left out
    ])
    payload = events_payload(md, "2026-12-16T22:30:00Z")
    assert payload["final"] is False and payload["count"] == 1
    assert payload["eventFields"] == ["count", "points"]
    assert payload["players"] == {"101": {
        "teamId": "1", "matchId": "501", "points": 92, "minutes": 94,
        "started": True, "cameOn": False, "leftAt": None,
        "events": {"4012": [2, 2], "4288": [1, 90]},
    }}
    json.dumps(payload, allow_nan=False)


def test_a_player_without_points_publishes_zero():
    md = events.MatchdayEvents(SEASON, 1, True, [PlayerMatch("7", "1", "501", None, _events(
        ev(1, -7), ev(2, -1, ke=8, mt=88), ev(3, 0, mt=88), ev(4, -12, ke=13, mt=93)))])
    assert events_payload(md, "x")["players"]["7"]["points"] == 0


def test_players_are_keyed_in_numeric_order():
    md = events.MatchdayEvents(SEASON, 1, True, [
        player_match(starter(p, 1, 1, [(4012, 1, 1)])) for p in ("100", "10", "2")
    ])
    assert list(events_payload(md, "x")["players"]) == ["2", "10", "100"]
