"""The client's retry behaviour, against a scripted session (no network)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import requests

from kickbase_xp import api
from kickbase_xp.api import KickbaseClient, KickbaseError, retry_after_seconds
from kickbase_xp.config import Credentials


class Response:
    def __init__(self, status: int, body: bytes = b"{}", headers: dict | None = None):
        self.status_code = status
        self.content = body
        self.text = body.decode()
        self.headers = requests.structures.CaseInsensitiveDict(headers or {})

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        import json

        return json.loads(self.content)


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        return self.responses.pop(0)


@pytest.fixture
def sleeps(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(api.time, "sleep", slept.append)
    return slept


def _client(responses) -> KickbaseClient:
    client = KickbaseClient(Credentials("x", "y"), delay=0)
    client._token = "token"  # skip the login
    client._session = Session(responses)
    return client


def test_a_429_waits_as_long_as_retry_after_says(sleeps):
    client = _client([Response(429, headers={"Retry-After": "7"}), Response(200, b'{"ok": 1}')])
    assert client.get("/x") == {"ok": 1}
    assert sleeps == [8.0]  # the stated block plus a second


def test_a_429_without_retry_after_waits_the_measured_minute(sleeps):
    client = _client([Response(429), Response(200, b'{"ok": 1}')])
    assert client.get("/x") == {"ok": 1}
    assert sleeps == [61.0]


def test_repeated_429s_give_up_after_max_retries(sleeps):
    client = _client([Response(429, headers={"Retry-After": "60"})] * 4)
    with pytest.raises(KickbaseError):
        client.get("/x")
    assert sleeps == [61.0] * 4


def test_server_errors_still_back_off_exponentially(sleeps):
    client = _client([Response(503), Response(503), Response(200, b"[]")])
    assert client.get("/x") == []
    assert len(sleeps) == 2 and 1 <= sleeps[0] < 2 and 2 <= sleeps[1] < 3


def test_retry_after_forms():
    now = datetime(2026, 12, 16, 22, 0, 0, tzinfo=timezone.utc)
    assert retry_after_seconds("60") == 60
    assert retry_after_seconds(" 0 ") == 0
    assert retry_after_seconds(None) == api.DEFAULT_RETRY_AFTER
    assert retry_after_seconds("soon") == api.DEFAULT_RETRY_AFTER
    assert retry_after_seconds("Wed, 16 Dec 2026 22:00:45 GMT", now=now) == 45
    assert retry_after_seconds("Wed, 16 Dec 2026 21:59:00 GMT", now=now) == 0
    assert retry_after_seconds("86400") == api.MAX_RETRY_AFTER
