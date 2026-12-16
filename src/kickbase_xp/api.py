"""Thin client for the unofficial Kickbase v4 API.

Only read endpoints are used. Requests are throttled and retried; this is an
unofficial API and the pipeline is a guest on it.
"""

from __future__ import annotations

import logging
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from .config import API_BASE, COMPETITION_BUNDESLIGA, Credentials

log = logging.getLogger(__name__)

USER_AGENT = "kickbase-xp/0.1 (+https://github.com/fundreas/litbase-pointcast)"

# Kickbase sits behind Cloudflare: 1,200 requests in a rolling minute, then a
# 429 with `Retry-After: 60` and a block that lasts the full minute (measured
# 2026-12-16). Retrying sooner only hits the block again, so a 429 waits for
# as long as the server says, or this long when it says nothing.
DEFAULT_RETRY_AFTER = 60.0
MAX_RETRY_AFTER = 300.0


def retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float:
    """Seconds to wait from a `Retry-After` header: delta-seconds or an HTTP date."""
    if not value:
        return DEFAULT_RETRY_AFTER
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return DEFAULT_RETRY_AFTER
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - (now or datetime.now(timezone.utc))).total_seconds()
    return min(max(seconds, 0.0), MAX_RETRY_AFTER)


class KickbaseError(RuntimeError):
    pass


class KickbaseClient:
    """Authenticated session against api.kickbase.com.

    Parameters
    ----------
    delay:
        Base pause between requests, in seconds. Jittered by +/-50%.
    """

    def __init__(
        self,
        credentials: Credentials,
        *,
        delay: float = 0.25,
        max_retries: int = 4,
        timeout: float = 30.0,
        competition_id: str = COMPETITION_BUNDESLIGA,
    ) -> None:
        self.credentials = credentials
        self.delay = delay
        self.max_retries = max_retries
        self.timeout = timeout
        self.competition_id = competition_id
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            }
        )
        self._token: str | None = None
        self._last_request = 0.0

    # ----------------------------------------------------------------- auth

    def login(self) -> dict[str, Any]:
        payload = {
            "em": self.credentials.email,
            "pass": self.credentials.password,
            "loy": False,
            "rep": {},
        }
        resp = self._session.post(
            f"{API_BASE}/v4/user/login", json=payload, timeout=self.timeout
        )
        if resp.status_code != 200:
            raise KickbaseError(f"Login failed ({resp.status_code}): {resp.text[:200]}")
        data = resp.json()
        token = data.get("tkn")
        if not token:
            raise KickbaseError("Login response contained no token")
        self._token = token
        self._session.headers["Authorization"] = f"Bearer {token}"
        log.info("Logged in as %s (token valid until %s)", data["u"]["name"], data.get("tknex"))
        return data

    # ------------------------------------------------------------- plumbing

    def _throttle(self) -> None:
        if self.delay <= 0:
            return
        wait = self.delay * random.uniform(0.5, 1.5)
        elapsed = time.monotonic() - self._last_request
        if elapsed < wait:
            time.sleep(wait - elapsed)

    def get(self, path: str, **params: Any) -> Any:
        if self._token is None:
            self.login()
        url = f"{API_BASE}{path}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self._session.get(url, params=params or None, timeout=self.timeout)
            except requests.RequestException as exc:  # network flake
                last_error = exc
                log.warning("GET %s failed (%s), retrying", path, exc)
            else:
                self._last_request = time.monotonic()
                if resp.status_code == 401:
                    log.info("Token rejected, re-authenticating")
                    self.login()
                    continue
                if resp.status_code == 404:
                    return None
                if resp.status_code == 429:
                    last_error = KickbaseError(f"429 for {path}")
                    # One second past the stated block, so the retry lands after it.
                    wait = retry_after_seconds(resp.headers.get("Retry-After")) + 1.0
                    log.warning("GET %s -> 429 (rate limited), waiting %.0fs", path, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    last_error = KickbaseError(f"{resp.status_code} for {path}")
                    backoff = 2**attempt + random.random()
                    log.warning("GET %s -> %s, backing off %.1fs", path, resp.status_code, backoff)
                    time.sleep(backoff)
                    continue
                if not resp.ok:
                    raise KickbaseError(f"GET {path} -> {resp.status_code}: {resp.text[:200]}")
                if not resp.content:
                    return None
                return resp.json()
            time.sleep(2**attempt)
        raise KickbaseError(f"GET {path} failed after {self.max_retries} attempts: {last_error}")

    # ------------------------------------------------------------ endpoints

    def table(self) -> list[dict[str, Any]]:
        """League table -- also the authoritative list of teams in the competition."""
        data = self.get(f"/v4/competitions/{self.competition_id}/table") or {}
        return data.get("it", [])

    def matchdays(self) -> dict[str, Any]:
        """All matchdays of the running season, with fixtures and their status."""
        return self.get(f"/v4/competitions/{self.competition_id}/matchdays") or {}

    def team_profile(self, team_id: str) -> dict[str, Any]:
        """Squad of one team: current market value, position, status per player."""
        return self.get(f"/v4/competitions/{self.competition_id}/teams/{team_id}/teamprofile") or {}

    def player(self, player_id: str) -> dict[str, Any]:
        """Player detail: names, status list, market value, upcoming fixtures."""
        return self.get(f"/v4/competitions/{self.competition_id}/players/{player_id}") or {}

    def player_performance(self, player_id: str) -> list[dict[str, Any]]:
        """Full per-matchday history, all seasons the player appeared in."""
        data = self.get(
            f"/v4/competitions/{self.competition_id}/players/{player_id}/performance"
        ) or {}
        return data.get("it", [])

    def match_details(self, match_id: str) -> dict[str, Any]:
        """One fixture: both clubs' starters (`t1lp`, `t2lp`) and benches (`t1nlp`, `t2nlp`)."""
        return self.get(f"/v4/matches/{match_id}/details") or {}

    def player_center(self, player_id: str, day_number: int) -> dict[str, Any]:
        """One player's points breakdown for one matchday of the running season.

        An unplayed or out-of-range `day_number` is not an error: it answers
        with the fixture, `mst: 0` and no events.
        """
        return (
            self.get(
                f"/v4/competitions/{self.competition_id}/playercenter/{player_id}",
                dayNumber=day_number,
            )
            or {}
        )

    def player_market_value(self, player_id: str, timeframe: int = 365) -> list[dict[str, Any]]:
        """Market-value history. `dt` is days since the Unix epoch."""
        data = self.get(
            f"/v4/competitions/{self.competition_id}/players/{player_id}/marketvalue/{timeframe}"
        ) or {}
        return data.get("it", [])
