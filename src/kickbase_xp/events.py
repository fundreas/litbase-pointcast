"""What every player was credited with on every matchday, action by action.

Kickbase serves the points breakdown only one player and one matchday at a
time (`playercenter`). A season recap for a ten-manager league would need
about 1,500 of those requests from a phone, past Kickbase's rate limit. The
numbers are the same for every league, so this module fetches them once,
commits them, and publishes one file per matchday (`/v1/events/`).

**Who.** `/v4/matches/{id}/details` lists both clubs' starters and benches,
including players who have since left the Bundesliga and so are missing from
today's squads (and from `performances`). Every listed player is asked for,
and only those who were on the pitch are kept.

**Two rules**, the same ones the app applies, so the counts match:

1. A reversal pair is dropped. An entry whose `cei` names an earlier entry,
   and whose points sum with it to exactly zero, cancels it: both go. Each
   entry is in at most one pair, taken in `ei` order, so a chain of
   award -> reversal -> re-award keeps the re-award, and the points that
   remain always add up to the player's `p`.
2. Zero-point entries are structural, not scoring actions. They are not
   counted, but they say who started, who came on and when a player left.

**Corrections.** Kickbase still revises points for a day or two after the
final whistle (`att: 3`). A matchday is therefore re-fetched on every run
until `CORRECTION_WINDOW` after its last kickoff, then marked final and never
fetched again.

**Storage.** One `data/events/{seasonId}/{matchday}.csv.gz` per matchday,
holding the raw entries (not the summaries), so a change of rule can be
replayed without calling Kickbase. Written with the deterministic
`archive.compress`, and only when the content changed. `index.json` next to
them records which matchdays are final.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .api import KickbaseError
from .archive import compress

log = logging.getLogger(__name__)

# Re-fetch a matchday until this long after its last kickoff, then freeze it.
CORRECTION_WINDOW = timedelta(hours=30)
# Matchdays without a file yet that one run fetches, oldest first. Matchdays
# already in their correction window are re-fetched regardless.
DEFAULT_BACKFILL = 6

MATCH_FINISHED = 2  # `st` in /matchdays, `mst` in details and playercenter

# Structural event type ids (`eti`), as named by /v4/live/eventtypes.
ETI_ENTERED = 0  # not in the catalogue; marks a player stepping onto the pitch
ETI_CAME_ON = -1  # "Eingewechselt"
ETI_WENT_OFF = -2  # "Ausgewechselt"
ETI_BENCH = -7  # "Auf Bank"
ETI_STARTED = -8  # "Von Anfang an gespielt"
ETI_FULL_TIME = -12
# The small-scale kind (`ke`) of the same moments, as a fallback.
KE_CAME_ON = 8
KE_WENT_OFF = 9
KE_FULL_TIME = 13
# Yellow-red and red: the catalogue's `dds` says "Suspended for next match day".
KE_SENT_OFF = frozenset({5, 6})

FIELDS = ("player_id", "team_id", "match_id", "points", "ei", "eti", "p", "mt", "ke", "cei", "att")
# Order of the per-`eti` pair in the published files.
EVENT_FIELDS = ("count", "points")


# ------------------------------------------------------------------ model


@dataclass(frozen=True)
class Event:
    ei: str
    eti: int
    p: int
    mt: int | None = None
    ke: int | None = None
    cei: str | None = None
    att: int | None = None


@dataclass
class PlayerMatch:
    """One player's raw breakdown for one fixture, as Kickbase served it."""

    player_id: str
    team_id: str | None
    match_id: str | None
    points: int | None  # absent, not 0, when he accrued nothing
    events: list[Event] = field(default_factory=list)


@dataclass
class Summary:
    on_pitch: bool
    started: bool
    came_on: bool
    left_at: int | None
    minutes: int | None
    # eti -> (count, summed points), scoring entries only, after both rules
    events: dict[int, tuple[int, int]]


@dataclass
class MatchdayEvents:
    season_id: str
    matchday: int
    final: bool
    players: list[PlayerMatch]


def _int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _str(value: Any) -> str | None:
    return None if value is None or value == "" else str(value)


def id_key(value: str | None) -> tuple[int, int, str]:
    """Numeric ids sort as numbers, anything else after them."""
    s = value or ""
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def parse_event(raw: Mapping[str, Any]) -> Event:
    return Event(
        ei=str(raw.get("ei", "")),
        eti=_int(raw.get("eti")) or 0,
        p=_int(raw.get("p")) or 0,
        mt=_int(raw.get("mt")),
        ke=_int(raw.get("ke")),
        cei=_str(raw.get("cei")),
        att=_int(raw.get("att")),
    )


def player_match(payload: Mapping[str, Any]) -> PlayerMatch:
    """A `playercenter` response, reduced to what the published file needs."""
    events = [parse_event(e) for e in payload.get("events") or []]
    events.sort(key=lambda e: id_key(e.ei))
    return PlayerMatch(
        player_id=str(payload.get("i")),
        team_id=_str(payload.get("tid")),
        match_id=_str(payload.get("mi")),
        points=_int(payload.get("p")),
        events=events,
    )


# ------------------------------------------------------------------ rules


def drop_reversals(events: Iterable[Event]) -> list[Event]:
    """Rule 1: remove reversal pairs that net to exactly zero.

    Taken in `ei` order (the order Kickbase created them), each entry can be
    part of one pair only. That matters for chains: A (+3), B (-3, cancels A),
    C (+3, cancels B) is an award, its withdrawal and its restoration. B pairs
    with A; C finds B already used and stays, which is what Kickbase's own
    `p` counts.
    """
    ordered = sorted(events, key=lambda e: id_key(e.ei))
    by_id = {e.ei: e for e in ordered}
    paired: set[str] = set()
    for entry in ordered:
        if entry.cei is None or entry.ei in paired:
            continue
        target = by_id.get(entry.cei)
        if target is None or target.ei in paired or target.ei == entry.ei:
            continue
        if entry.p + target.p == 0:
            paired.update((entry.ei, target.ei))
    return [e for e in ordered if e.ei not in paired]


def scoring(events: Iterable[Event]) -> list[Event]:
    """Rule 2: zero-point entries are structural, not scoring actions."""
    return [e for e in events if e.p != 0]


def _first_minute(events: Iterable[Event], etis: set[int], kes: set[int]) -> int | None:
    minutes = [e.mt for e in events if (e.eti in etis or e.ke in kes) and e.mt is not None]
    return min(minutes) if minutes else None


def summarise(pm: PlayerMatch) -> Summary:
    kept = drop_reversals(pm.events)
    structural = [e for e in kept if e.p == 0]
    etis = {e.eti for e in structural}

    came_on_at = _first_minute(structural, {ETI_CAME_ON}, {KE_CAME_ON})
    entered_at = _first_minute(structural, {ETI_ENTERED}, set())
    # `-8` is the explicit flag, but it is sometimes missing for a starter;
    # stepping on at minute 0 without coming off the bench says the same.
    # (Starters get another `0` at 45, for the second half; the first counts.)
    # A `0` later in the match with no `-1` is a substitute whose flag is missing.
    started = ETI_STARTED in etis or (
        entered_at == 0 and came_on_at is None and ETI_BENCH not in etis
    )
    came_on = not started and (came_on_at is not None or entered_at is not None)
    on_pitch = started or came_on

    left_at = None
    minutes = None
    if on_pitch:
        # Off by substitution, or by a card that survived rule 1. A card
        # shown after he was substituted does not move the exit.
        exits = [
            e.mt
            for e in kept
            if e.mt is not None
            and (e.eti == ETI_WENT_OFF or e.ke == KE_WENT_OFF or e.ke in KE_SENT_OFF)
        ]
        left_at = min(exits) if exits else None
        entry = 0 if started else (came_on_at if came_on_at is not None else entered_at)
        full_time = _first_minute(structural, {ETI_FULL_TIME}, {KE_FULL_TIME})
        if full_time is None:
            seen = [e.mt for e in pm.events if e.mt is not None]
            full_time = max(seen) if seen else None
        end = left_at if left_at is not None else full_time
        if entry is not None and end is not None:
            minutes = max(end - entry, 0)

    totals: dict[int, tuple[int, int]] = {}
    for e in scoring(kept):
        count, points = totals.get(e.eti, (0, 0))
        totals[e.eti] = (count + 1, points + e.p)
    return Summary(
        on_pitch=on_pitch,
        started=started,
        came_on=came_on,
        left_at=left_at,
        minutes=minutes,
        events=dict(sorted(totals.items())),
    )


# ------------------------------------------------------------------ store


def matchday_path(root: Path | str, season_id: str, matchday: int) -> Path:
    return Path(root) / str(season_id) / f"{matchday}.csv.gz"


def manifest_path(root: Path | str, season_id: str) -> Path:
    return Path(root) / str(season_id) / "index.json"


def render(players: Iterable[PlayerMatch]) -> str:
    """The CSV body of one matchday: one row per raw entry, sorted."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(FIELDS)
    for pm in sorted(players, key=lambda p: id_key(p.player_id)):
        head = [pm.player_id, pm.team_id or "", pm.match_id or "", _blank(pm.points)]
        for e in sorted(pm.events, key=lambda e: id_key(e.ei)):
            writer.writerow(
                [*head, e.ei, e.eti, e.p, _blank(e.mt), _blank(e.ke), e.cei or "", _blank(e.att)]
            )
    return out.getvalue()


def _blank(value: int | None) -> str | int:
    return "" if value is None else value


def parse(text: str) -> list[PlayerMatch]:
    players: dict[str, PlayerMatch] = {}
    for rec in csv.DictReader(io.StringIO(text, newline="")):
        pid = rec.get("player_id")
        if not pid:
            continue
        pm = players.get(pid)
        if pm is None:
            pm = players[pid] = PlayerMatch(
                player_id=pid,
                team_id=_str(rec.get("team_id")),
                match_id=_str(rec.get("match_id")),
                points=_int(rec.get("points")),
            )
        pm.events.append(parse_event(rec))
    return list(players.values())


def load_manifest(root: Path | str, season_id: str) -> dict[int, dict[str, Any]]:
    path = manifest_path(root, season_id)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(md): dict(info) for md, info in raw.get("matchdays", {}).items()}


def write_manifest(root: Path | str, season_id: str, manifest: Mapping[int, Mapping]) -> bool:
    """Returns whether the file changed. Sorted and timestamp-free, so it only
    changes when a matchday is added or turns final."""
    # Matchdays in numeric order (`sort_keys` would put 10 before 2).
    body = {"matchdays": {str(md): dict(sorted(manifest[md].items())) for md in sorted(manifest)}}
    text = json.dumps(body, indent=1) + "\n"
    return _write_if_changed(manifest_path(root, season_id), text.encode("utf-8"))


def write_matchday(
    root: Path | str, season_id: str, matchday: int, players: Iterable[PlayerMatch]
) -> bool:
    """Returns whether the file changed. An identical re-fetch leaves it untouched."""
    return _write_if_changed(
        matchday_path(root, season_id, matchday), compress(render(players))
    )


def _write_if_changed(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def load_matchday(root: Path | str, season_id: str, matchday: int) -> list[PlayerMatch]:
    with gzip.open(matchday_path(root, season_id, matchday), "rt", encoding="utf-8") as fh:
        return parse(fh.read())


def load_season(root: Path | str | None, season_id: str) -> list[MatchdayEvents]:
    """Every committed matchday of a season, oldest first."""
    if root is None:
        return []
    manifest = load_manifest(root, season_id)
    out = []
    for md in sorted(manifest):
        if not matchday_path(root, season_id, md).exists():
            log.warning("events: matchday %d is in the manifest but has no file", md)
            continue
        out.append(
            MatchdayEvents(
                season_id=str(season_id),
                matchday=md,
                final=bool(manifest[md].get("final")),
                players=load_matchday(root, season_id, md),
            )
        )
    return out


# ------------------------------------------------------------------ fetch


@dataclass(frozen=True)
class FinishedMatchday:
    matchday: int
    match_ids: tuple[str, ...]
    last_kickoff: datetime


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def finished_matchdays(payload: Mapping[str, Any]) -> list[FinishedMatchday]:
    """Matchdays of the running season whose every fixture is played out.

    One postponed fixture holds its whole matchday back until it is played:
    a half-fetched matchday would look complete to a consumer.
    """
    out = []
    for md in payload.get("it", []):
        matches = md.get("it") or []
        day = _int(md.get("day"))
        if not matches or day is None:
            continue
        if any(_int(m.get("st")) != MATCH_FINISHED for m in matches):
            continue
        kickoffs = [_parse_time(m.get("dt")) for m in matches]
        if any(k is None for k in kickoffs):
            continue
        out.append(
            FinishedMatchday(
                matchday=day,
                match_ids=tuple(sorted((str(m["mi"]) for m in matches), key=id_key)),
                last_kickoff=max(kickoffs),  # type: ignore[type-var]
            )
        )
    return sorted(out, key=lambda m: m.matchday)


def is_final(last_kickoff: datetime, fetched_at: datetime) -> bool:
    """A fetch at least `CORRECTION_WINDOW` after the last kickoff is the last one."""
    return fetched_at >= last_kickoff + CORRECTION_WINDOW


def plan(
    finished: Iterable[FinishedMatchday],
    manifest: Mapping[int, Mapping[str, Any]],
    *,
    max_backfill: int | None = DEFAULT_BACKFILL,
) -> list[FinishedMatchday]:
    """What this run fetches: every matchday in its correction window, plus
    up to `max_backfill` that have no file yet, oldest first."""
    pending = [m for m in finished if not manifest.get(m.matchday, {}).get("final")]
    refresh = [m for m in pending if m.matchday in manifest]
    new = [m for m in pending if m.matchday not in manifest]
    if max_backfill is not None:
        new = new[: max(max_backfill, 0)]
    return sorted(refresh + new, key=lambda m: m.matchday)


def _lineup_ids(details: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("t1lp", "t1nlp", "t2lp", "t2nlp"):
        for p in details.get(key) or []:
            pid = _str(p.get("i"))
            if pid and pid not in ids:
                ids.append(pid)
    return ids


def fetch_matchday(
    client, md: FinishedMatchday, previous: Iterable[PlayerMatch] = ()
) -> list[PlayerMatch]:
    """Everybody who was on the pitch in `md`: one details call per fixture,
    one playercenter call per listed player (starters and bench).

    `previous` is what an earlier fetch of the same matchday stored. A player
    who changed clubs since is answered with his new club's fixture of that
    day number, which is not this one; his earlier entries are kept then.
    """
    stored = {(p.player_id, p.match_id): p for p in previous}
    players: list[PlayerMatch] = []
    skipped = 0
    for match_id in md.match_ids:
        details = client.match_details(match_id)
        ids = _lineup_ids(details)
        if not ids:
            raise KickbaseError(f"match {match_id} (matchday {md.matchday}) lists no lineups")
        for pid in ids:
            payload = client.player_center(pid, md.matchday)
            pm = player_match(payload)
            if pm.match_id != match_id:
                kept = stored.get((pid, match_id))
                if kept is not None:
                    players.append(kept)
                    continue
                skipped += 1
                log.debug("events: player %s on matchday %d answered with match %s, not %s",
                          pid, md.matchday, pm.match_id, match_id)
                continue
            if summarise(pm).on_pitch:
                players.append(pm)
    if skipped:
        log.warning("events: matchday %d: %d players answered for another fixture, left out",
                    md.matchday, skipped)
    return players


def fetch_events(
    client,
    season_id: str,
    matchdays_payload: Mapping[str, Any],
    root: Path | str,
    *,
    now: datetime | None = None,
    max_backfill: int | None = DEFAULT_BACKFILL,
) -> dict[str, Any]:
    """The fetch step: refresh every unfinalised, finished matchday.

    A matchday that fails is left as it was (no partial file) and retried on
    the next run; the step stops there, since a failure is usually the rate
    limit or the session and the next request would fail the same way.
    """
    now = now or datetime.now(timezone.utc)
    manifest = load_manifest(root, season_id)
    todo = plan(finished_matchdays(matchdays_payload), manifest, max_backfill=max_backfill)
    result: dict[str, Any] = {"fetched": [], "changed": [], "final": [], "failed": None}
    for md in todo:
        log.info("events: matchday %d (%d fixtures)", md.matchday, len(md.match_ids))
        previous = (
            load_matchday(root, season_id, md.matchday)
            if matchday_path(root, season_id, md.matchday).exists()
            else []
        )
        try:
            players = fetch_matchday(client, md, previous)
        except KickbaseError as exc:
            log.error("events: matchday %d failed, retrying next run: %s", md.matchday, exc)
            result["failed"] = md.matchday
            break
        final = is_final(md.last_kickoff, now)
        if write_matchday(root, season_id, md.matchday, players):
            result["changed"].append(md.matchday)
        manifest[md.matchday] = {
            "final": final,
            "lastKickoff": md.last_kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        # After every matchday, so an interrupted backfill keeps what it has.
        write_manifest(root, season_id, manifest)
        result["fetched"].append(md.matchday)
        if final:
            result["final"].append(md.matchday)
        log.info("events: matchday %d: %d players%s", md.matchday, len(players),
                 ", final" if final else "")
    return result
