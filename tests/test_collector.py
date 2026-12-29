import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from amusequeue import collector
from amusequeue.storage import LocalStorage
from amusequeue.themeparks_client import ThemeParksError

LIVE = (Path(__file__).parent / "fixtures" / "live.json").read_bytes()
FETCHED_AT = datetime(2026, 12, 29, 0, 7, 42, tzinfo=UTC)
KEY = "raw/live/date=2026-12-29/000742.json"


class FakeClient:
    def __init__(self, result):
        self.result = result

    def get_live(self, park_id):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_saves_the_untouched_response(tmp_path):
    storage = LocalStorage(tmp_path)

    result = collector.collect(FakeClient(LIVE), storage, "park", FETCHED_AT)

    assert result == {"key": KEY, "rides": 54}
    assert storage.list_keys("") == [KEY]
    assert storage.get_bytes(KEY) == LIVE


def test_failed_fetch_raises_and_saves_nothing(tmp_path):
    storage = LocalStorage(tmp_path)

    with pytest.raises(ThemeParksError):
        collector.collect(FakeClient(ThemeParksError("down")), storage, "park", FETCHED_AT)

    assert storage.list_keys("") == []


def test_handler_uses_the_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PARK_ID", "park")
    monkeypatch.setenv("PARK_TIMEZONE", "America/Los_Angeles")
    monkeypatch.setenv("THEMEPARKS_API_KEY", "test-key")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(collector, "ThemeParksClient", lambda key: FakeClient(LIVE))

    result = collector.handler({}, None)

    assert LocalStorage(tmp_path).list_keys("") == [result["key"]]


def test_imports_stay_light():
    # A fresh Python, because other tests may already have loaded these.
    code = (
        "import sys, amusequeue.collector; "
        "print([m for m in ('pandas', 'pyarrow', 'lightgbm') if m in sys.modules])"
    )

    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert output.stdout.strip() == "[]"
