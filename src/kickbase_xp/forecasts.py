"""One stored forecast per matchday, frozen at that matchday's first kickoff.

The site is rebuilt from scratch on every run and several runs happen a day.
Without a store, a matchday that has kicked off would keep being re-forecast
with half its results known, and the numbers managers actually picked their
team from would be gone. So:

* A matchday is **started** once the earliest kickoff of any of its matches
  has passed. That is decided once per run, against the run's own `now`.
* A run that begins before that instant trains and overwrites
  `data/forecasts/{seasonId}/{matchday}.json`.
* A run that begins after it trains nothing for that matchday and serves the
  stored file as it is. The file is never written again.
* A run that began before kickoff but only finished training after it leaves
  the stored file alone too (the clock is read once more right before the
  write) and serves the stored one.

The file holds everything published for the matchday (the matchday payload,
the per-player feature digests and the lineups), so serving it needs no model.

**Reconstruction.** A started matchday with no stored file (the seasons'
matchdays played before this store existed, or a run that missed a kickoff)
is recreated with `now` set just before its first kickoff and the archived
status snapshot of the day before. Such a file is marked `backfilled: true`:
it is what the model would have said, not what was served.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import features
from .publish import build_forecast, stamp
from .train import PredictionRun, current_season_id, first_kickoffs, next_matchday, run_training

log = logging.getLogger(__name__)

# How long before the first kickoff a reconstructed forecast pretends to run.
RECONSTRUCT_LEAD = timedelta(minutes=1)


def forecast_path(root: Path | str, season_id: str, matchday: int) -> Path:
    return Path(root) / str(season_id) / f"{int(matchday)}.json"


def load(root: Path | str, season_id: str, matchday: int) -> dict[str, Any] | None:
    path = forecast_path(root, season_id, matchday)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_season(root: Path | str | None, season_id: str) -> list[dict[str, Any]]:
    """Every stored forecast of a season, oldest matchday first."""
    if root is None:
        return []
    folder = Path(root) / str(season_id)
    matchdays = sorted(int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit())
    return [load(root, season_id, md) for md in matchdays]


def write(root: Path | str, forecast: dict[str, Any]) -> Path:
    path = forecast_path(root, forecast["seasonId"], forecast["matchday"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(forecast, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


@dataclass
class Resolved:
    forecast: dict[str, Any]
    # trained       -- produced by this run and stored
    # frozen        -- the matchday has started; the stored file, untouched
    # straddled     -- trained, but kickoff passed meanwhile; the stored file
    # reconstructed -- started with nothing stored (or forced); recreated as
    #                  of just before kickoff and stored as `backfilled`
    source: str
    run: PredictionRun | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _reconstruct(
    conn: sqlite3.Connection,
    root: Path | str,
    matchday: int,
    first_kickoff: datetime,
    generated_at: datetime,
    **train_kwargs: Any,
) -> Resolved:
    run = run_training(
        conn,
        now=first_kickoff - RECONSTRUCT_LEAD,
        matchday=matchday,
        status_as_of=first_kickoff,
        **train_kwargs,
    )
    forecast = build_forecast(
        run,
        feature_rows=run.feature_rows,
        first_kickoff=first_kickoff,
        generated_at=stamp(generated_at),
        backfilled=True,
    )
    write(root, forecast)
    log.info(
        "matchday %d: reconstructed as of %s (status snapshot %s)",
        matchday,
        stamp(first_kickoff - RECONSTRUCT_LEAD),
        run.metadata.get("status_snapshot") or "none",
    )
    return Resolved(forecast, "reconstructed", run)


def resolve(
    conn: sqlite3.Connection,
    root: Path | str,
    *,
    now: datetime,
    matchday: int | None = None,
    overwrite_frozen: bool = False,
    clock: Callable[[], datetime] = _utcnow,
    max_seasons: int | None = features.DEFAULT_MAX_SEASONS,
    **train_kwargs: Any,
) -> Resolved:
    """The forecast this run publishes for its target matchday.

    `now` is when the run began; `clock` is read once, right before a write,
    to catch a run that straddled the kickoff. `overwrite_frozen` lets an
    explicit request replace the stored forecast of a started matchday, by
    reconstruction.
    """
    matrix = features.build_matrix(conn, now=now, max_seasons=max_seasons)
    if matrix.empty:
        raise ValueError("feature matrix is empty -- run `kickbase-xp fetch` first")
    season_id = current_season_id(matrix)
    target = matchday if matchday is not None else next_matchday(matrix, season_id)
    first = first_kickoffs(matrix, season_id).get(target)
    stored = load(root, season_id, target)
    train_kwargs["max_seasons"] = max_seasons

    if first is None or now < first:
        run = run_training(conn, now=now, matchday=target, matrix=matrix, **train_kwargs)
        forecast = build_forecast(run, feature_rows=run.feature_rows, first_kickoff=first)
        if stored is not None and first is not None and clock() >= first:
            log.warning(
                "matchday %d kicked off while this run was training; keeping the stored "
                "forecast of %s",
                target,
                stored.get("generatedAt"),
            )
            return Resolved(stored, "straddled")
        write(root, forecast)
        return Resolved(forecast, "trained", run)

    if stored is not None and not overwrite_frozen:
        log.info(
            "matchday %d started at %s; serving the forecast frozen at %s",
            target,
            stamp(first),
            stored.get("generatedAt"),
        )
        return Resolved(stored, "frozen")

    if stored is not None:
        log.warning("matchday %d: overwriting its frozen forecast on request", target)
    return _reconstruct(conn, root, target, first, now, **train_kwargs)


def backfill(
    conn: sqlite3.Connection,
    root: Path | str,
    *,
    now: datetime,
    matchday: int | None = None,
    overwrite_frozen: bool = False,
    max_seasons: int | None = features.DEFAULT_MAX_SEASONS,
    **train_kwargs: Any,
) -> list[tuple[int, str]]:
    """Recreate the forecast of every started matchday that has none.

    Safe to re-run: a matchday whose file is itself a reconstruction is
    recreated, one whose file was really served is kept unless
    `overwrite_frozen`. Returns `(matchday, "reconstructed" | "kept")`.
    """
    matrix = features.build_matrix(conn, now=now, max_seasons=max_seasons)
    if matrix.empty:
        raise ValueError("feature matrix is empty -- run `kickbase-xp fetch` first")
    season_id = current_season_id(matrix)
    firsts = first_kickoffs(matrix, season_id)
    if matchday is not None and (matchday not in firsts or firsts[matchday] > now):
        raise ValueError(f"matchday {matchday} has not started; there is nothing to backfill")
    train_kwargs["max_seasons"] = max_seasons

    done = []
    for md in sorted(firsts):
        if firsts[md] > now or (matchday is not None and md != matchday):
            continue
        stored = load(root, season_id, md)
        if stored is not None and not stored.get("backfilled") and not overwrite_frozen:
            done.append((md, "kept"))
            continue
        _reconstruct(conn, root, md, firsts[md], now, **train_kwargs)
        done.append((md, "reconstructed"))
    return done
