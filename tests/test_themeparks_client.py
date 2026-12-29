import pytest
import requests

from amusequeue.themeparks_client import ThemeParksClient, ThemeParksError


class FakeResponse:
    def __init__(self, status_code, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.text = content.decode()
        self.headers = headers or {}


class FakeSession:
    """Hands out the given results in order and remembers each call."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def make_client(*results):
    session = FakeSession(*results)
    waits = []
    return ThemeParksClient("test-key", session=session, sleep=waits.append), session, waits


def test_sends_key_and_timeout_and_returns_bytes():
    client, session, _ = make_client(FakeResponse(200, b'{"ok": true}'))

    assert client.get_live("park") == b'{"ok": true}'
    url, kwargs = session.calls[0]
    assert url == "https://api.themeparks.wiki/v1/entity/park/live"
    assert kwargs["headers"] == {"x-api-key": "test-key"}
    assert kwargs["timeout"] > 0


def test_history_and_schedule_addresses():
    client, session, _ = make_client(*[FakeResponse(200) for _ in range(3)])

    client.get_history("park", "2026-12-27")
    client.get_schedule("park")
    client.get_schedule("park", 2026, 1)

    assert session.calls[0][0].endswith("/park/history")
    assert session.calls[0][1]["params"] == {"date": "2026-12-27"}
    assert session.calls[1][0].endswith("/park/schedule")
    assert session.calls[2][0].endswith("/park/schedule/2026/01")


def test_retries_with_backoff():
    client, _, waits = make_client(
        requests.ConnectionError(), requests.Timeout(), FakeResponse(503), FakeResponse(200, b"ok")
    )

    assert client.get_live("park") == b"ok"
    assert waits == [1, 2, 4]


def test_waits_as_long_as_retry_after_says():
    client, _, waits = make_client(
        FakeResponse(429, headers={"Retry-After": "37"}), FakeResponse(200)
    )

    client.get_live("park")

    assert waits == [37]


def test_gives_up_after_four_attempts():
    client, session, _ = make_client(*[FakeResponse(500) for _ in range(4)])

    with pytest.raises(ThemeParksError, match="after 4 attempts"):
        client.get_live("park")
    assert len(session.calls) == 4


def test_does_not_retry_a_bad_key():
    client, session, waits = make_client(FakeResponse(401, b"bad key"))

    with pytest.raises(ThemeParksError, match="401"):
        client.get_live("park")
    assert len(session.calls) == 1
    assert waits == []
