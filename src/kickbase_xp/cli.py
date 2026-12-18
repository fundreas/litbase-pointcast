"""Command line entry point.

    kickbase-xp fetch      # API -> data/history.sqlite
    kickbase-xp predict    # features -> two-stage model -> next matchday
                           # (--team X: that team's expected lineup)
    kickbase-xp publish    # predictions -> site/v1/*.json; a matchday that has
                           # kicked off is served from data/forecasts/, frozen
    kickbase-xp run        # all three, i.e. what the scheduled Action does
    kickbase-xp backfill-forecasts  # recreate the stored forecast of started
                           # matchdays that have none (one-off, re-runnable)
    kickbase-xp validate   # walk-forward MAE report (local, one-time)
    kickbase-xp features   # dump the feature matrix for inspection
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import archive, db, events, features, forecasts
from .api import KickbaseClient
from .config import (
    COMPETITION_BUNDESLIGA,
    DEFAULT_DB_PATH,
    DEFAULT_EVENTS_DIR,
    DEFAULT_FORECASTS_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_SNAPSHOT_DIR,
    POSITIONS,
    load_credentials,
    load_dotenv,
)
from .fetch import run_fetch
from .lineups import lineups_for_run
from .publish import publish
from .rankings import build_rankings
from .train import run_training
from .validate import historical_status, walk_forward


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _connect(args: argparse.Namespace):
    """Open the working database and replay the committed daily archive.

    The SQLite file is a cache that a fresh CI runner does not have; the
    snapshots in `data/snapshots/` are the part that is actually committed.
    """
    conn = db.connect(args.db)
    archive.load_snapshots(conn, args.snapshots)
    return conn


def _client(args: argparse.Namespace) -> KickbaseClient:
    return KickbaseClient(
        load_credentials(), delay=args.delay, competition_id=args.competition
    )


def cmd_fetch(args: argparse.Namespace) -> int:
    conn = db.connect(args.db)
    try:
        result = run_fetch(
            _client(args),
            conn,
            snapshot_dir=args.snapshots,
            skip_performances=args.skip_performances,
            skip_market_values=args.skip_market_values,
            skip_events=args.skip_events,
            events_dir=args.events,
            events_backfill=args.events_backfill,
            player_limit=args.limit,
        )
    finally:
        conn.close()
    print(
        f"season {result['season_id']}, current matchday {result['current_matchday']}\n"
        + "\n".join(f"  {k:<18}{v:>8}" for k, v in result["counts"].items())
    )
    ev = result.get("events")
    if ev is not None:
        print(
            f"events: fetched {ev['fetched'] or 'none'}, changed {ev['changed'] or 'none'}, "
            f"final {ev['final'] or 'none'}"
        )
        if ev["failed"] is not None:
            print(f"events: matchday {ev['failed']} failed; it is retried on the next run")
    return 0


def _predict(args: argparse.Namespace):
    conn = _connect(args)
    try:
        run = run_training(
            conn,
            max_seasons=args.seasons,
            matchday=args.matchday,
            auto_select=not args.no_auto_select,
            force_predictor=args.predictor,
        )
    finally:
        conn.close()
    return run


def cmd_predict(args: argparse.Namespace) -> int:
    run = _predict(args)
    if args.team:
        return _print_lineup(run, args.team)
    cols = ["last_name", "team_name", "position_label", "status_label", "xP", "p20", "p80",
            "p_start"]
    top = run.predictions[cols].head(args.top)
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(f"\nMatchday {run.matchday} — predictor: {run.metadata['predictor']}\n")
        print(top.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if args.out_csv:
        run.predictions.to_csv(args.out_csv, index=False)
        print(f"\nwrote {args.out_csv}")
    return 0


def _print_lineup(run, team: str) -> int:
    result = lineups_for_run(run)
    wanted = team.strip().lower()
    match = [t for t in result.teams
             if t.team_id == team or (t.team_name or "").lower() == wanted]
    if not match:
        names = ", ".join(f"{t.team_id} {t.team_name}" for t in result.teams)
        print(f"no team {team!r} on matchday {run.matchday}. Teams: {names}")
        return 1
    t = match[0]
    print(f"\n{t.team_name} -- matchday {run.matchday}, {t.formation} "
          f"({t.bounds.source}), confidence {t.confidence or 0:.2f}\n")
    names = run.predictions.set_index(run.predictions["player_id"].astype(str))["last_name"]
    p = t.players.assign(name=t.players["player_id"].astype(str).map(names),
                         pos=t.players["position"].map(POSITIONS))
    p["replaces"] = p["replaces"].map(names)
    p["replaced_by"] = p["replaced_by"].map(names)
    cols = ["pos", "depth_rank", "name", "tier", "p_start", "p_play", "p_squad",
            "replaced_by", "replaces"]
    with pd.option_context("display.width", 160):
        print(p[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return 0


def _train_kwargs(args: argparse.Namespace) -> dict:
    return {
        "max_seasons": args.seasons,
        "auto_select": not args.no_auto_select,
        "force_predictor": args.predictor,
    }


def cmd_publish(args: argparse.Namespace, now: datetime | None = None) -> int:
    # Read once: this is the instant the freeze rule compares kickoffs with.
    now = now or datetime.now(timezone.utc)
    conn = _connect(args)
    try:
        resolved = forecasts.resolve(
            conn,
            args.forecasts,
            now=now,
            matchday=args.matchday,
            overwrite_frozen=args.overwrite_frozen,
            **_train_kwargs(args),
        )
        forecast = resolved.forecast
        season_rankings = build_rankings(conn, forecast["seasonId"])
    finally:
        conn.close()
    # From the committed files, so a `--skip-fetch` run publishes them too.
    season_events = events.load_season(args.events, forecast["seasonId"])
    result = publish(
        None,
        Path(args.out),
        forecast=forecast,
        history=forecasts.load_season(args.forecasts, forecast["seasonId"]),
        rankings=season_rankings,
        events=season_events,
        base_url=args.base_url,
        now=now,
    )
    print(
        f"matchday {result['matchday']}: {result['files']} files -> {result['out_dir']} "
        f"(predictor: {forecast['predictor']}, forecast {resolved.source}, "
        f"generated {forecast['generatedAt']})"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    now = datetime.now(timezone.utc)
    conn = db.connect(args.db)
    try:
        run_fetch(
            _client(args),
            conn,
            snapshot_dir=args.snapshots,
            skip_performances=args.skip_performances,
            skip_market_values=args.skip_market_values,
            skip_events=args.skip_events,
            events_dir=args.events,
            events_backfill=args.events_backfill,
        )
    finally:
        conn.close()
    return cmd_publish(args, now)


def cmd_backfill_forecasts(args: argparse.Namespace) -> int:
    conn = _connect(args)
    try:
        done = forecasts.backfill(
            conn,
            args.forecasts,
            now=datetime.now(timezone.utc),
            matchday=args.matchday,
            overwrite_frozen=args.overwrite_frozen,
            **_train_kwargs(args),
        )
    finally:
        conn.close()
    for md, action in done:
        note = " (a served forecast; --overwrite-frozen replaces it)" if action == "kept" else ""
        print(f"matchday {md:>2}: {action}{note}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    conn = _connect(args)
    try:
        matrix = features.build_matrix(conn, max_seasons=args.seasons)
        status = historical_status(conn, matrix) if args.historical_status else None
        result = walk_forward(
            matrix,
            season_id=args.season,
            first_matchday=args.first_matchday,
            last_matchday=args.last_matchday,
            fit_quantiles=args.quantiles,
            evaluate_lineups=not args.no_lineups,
            status=status,
        )
    finally:
        conn.close()
    print("\n" + result.report() + "\n")
    if args.out_csv:
        result.per_fold.to_csv(args.out_csv, index=False)
        print(f"per-fold results -> {args.out_csv}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    conn = _connect(args)
    try:
        matrix = features.build_matrix(conn, max_seasons=args.seasons)
    finally:
        conn.close()
    if args.out_csv:
        matrix.to_csv(args.out_csv, index=False)
        print(f"{len(matrix)} rows -> {args.out_csv}")
    else:
        with pd.option_context("display.width", 200, "display.max_columns", 60):
            print(matrix.head(args.top).to_string(index=False))
    print(f"\n{len(matrix)} rows, {int(matrix['completed'].sum())} completed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kickbase-xp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH),
                   help="working SQLite cache (rebuilt from the API; not committed)")
    p.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOT_DIR),
                   help="committed daily status/market-value archive")
    p.add_argument("--events", default=str(DEFAULT_EVENTS_DIR),
                   help="committed per-matchday points breakdowns")
    p.add_argument("--forecasts", default=str(DEFAULT_FORECASTS_DIR),
                   help="committed per-matchday forecasts, frozen at first kickoff")
    sub = p.add_subparsers(dest="command", required=True)

    def add_api_args(sp):
        sp.add_argument("--delay", type=float, default=0.25,
                        help="seconds between API requests (courtesy throttle)")
        sp.add_argument("--competition", default=COMPETITION_BUNDESLIGA)
        sp.add_argument("--skip-performances", action="store_true")
        sp.add_argument("--skip-market-values", action="store_true")
        sp.add_argument("--skip-events", action="store_true",
                        help="do not fetch per-player match events")
        sp.add_argument("--events-backfill", type=int, default=events.DEFAULT_BACKFILL,
                        metavar="N",
                        help="matchdays without an events file to fetch this run, oldest "
                             "first (default %(default)s); ones in their correction window "
                             "are always re-fetched")

    def add_model_args(sp):
        sp.add_argument("--seasons", type=int, default=features.DEFAULT_MAX_SEASONS,
                        help="how many recent seasons to train on (0 = all)")
        sp.add_argument("--matchday", type=int, default=None,
                        help="target matchday (default: the next one)")
        sp.add_argument("--predictor", choices=["two_stage_lgbm", "form_x_startshare"],
                        default=None, help="force a predictor instead of auto-selecting")
        sp.add_argument("--no-auto-select", action="store_true",
                        help="skip the recent-matchday model-vs-baseline check")

    def add_freeze_args(sp):
        sp.add_argument("--overwrite-frozen", action="store_true",
                        help="replace the stored forecast of a matchday that has already "
                             "kicked off, recreating it as of just before its first kickoff "
                             "(marked backfilled); without this a frozen forecast is never "
                             "rewritten")

    sp = sub.add_parser("fetch", help="refresh the SQLite history from the Kickbase API")
    add_api_args(sp)
    sp.add_argument("--limit", type=int, default=None, help="only the first N players (debug)")
    sp.set_defaults(func=cmd_fetch)

    sp = sub.add_parser("predict", help="train and print the next matchday")
    add_model_args(sp)
    sp.add_argument("--top", type=int, default=25)
    sp.add_argument("--team", default=None,
                    help="print this team's expected lineup instead (team id or name)")
    sp.add_argument("--out-csv", default=None)
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("publish", help="train and write the static JSON API")
    add_model_args(sp)
    add_freeze_args(sp)
    sp.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    sp.add_argument("--base-url", default=os.environ.get("KICKBASE_XP_BASE_URL"),
                    help="deployed site root, advertised as the OpenAPI server")
    sp.set_defaults(func=cmd_publish)

    sp = sub.add_parser("run", help="fetch + train + publish (the scheduled job)")
    add_api_args(sp)
    add_model_args(sp)
    add_freeze_args(sp)
    sp.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    sp.add_argument("--base-url", default=os.environ.get("KICKBASE_XP_BASE_URL"),
                    help="deployed site root, advertised as the OpenAPI server")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser(
        "backfill-forecasts",
        help="recreate the stored forecast of started matchdays that have none",
        description="For every matchday of the season that has kicked off and has no "
                    "stored forecast (or only a backfilled one), run the model as of just "
                    "before its first kickoff and store the result, marked backfilled. "
                    "--matchday limits it to one. Re-runnable; not part of the scheduled run.",
    )
    add_model_args(sp)
    add_freeze_args(sp)
    sp.set_defaults(func=cmd_backfill_forecasts)

    sp = sub.add_parser("validate", help="walk-forward MAE against the baselines")
    sp.add_argument("--seasons", type=int, default=features.DEFAULT_MAX_SEASONS)
    sp.add_argument("--season", default=None, help="Kickbase season id (default: latest)")
    sp.add_argument("--first-matchday", type=int, default=6)
    sp.add_argument("--last-matchday", type=int, default=None)
    sp.add_argument("--quantiles", action="store_true", help="also fit quantile models (slower)")
    sp.add_argument("--no-lineups", action="store_true",
                    help="skip expected-XI assembly and tier calibration")
    sp.add_argument("--historical-status", action="store_true",
                    help="cap probabilities with the archived status of the day before kickoff "
                         "(only exists from 2026-09-10 on)")
    sp.add_argument("--out-csv", default=None)
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("features", help="build and inspect the feature matrix")
    sp.add_argument("--seasons", type=int, default=features.DEFAULT_MAX_SEASONS)
    sp.add_argument("--top", type=int, default=10)
    sp.add_argument("--out-csv", default=None)
    sp.set_defaults(func=cmd_features)
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
