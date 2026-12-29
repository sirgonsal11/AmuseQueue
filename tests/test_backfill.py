import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from themeparks._raw import _parse_raw_history

from amusequeue import backfill
from amusequeue.config import ConfigError, load_settings
from amusequeue.storage import LocalStorage

ZONE = "America/Los_Angeles"
DAY = date(2026, 12, 27)
FIXTURES = Path(__file__).parent / "fixtures"

SCHEDULE = [
    {"date": "2026-12-27", "type": "OPERATING",
     "openingTime": "2026-12-27T08:00:00-08:00", "closingTime": "2026-12-27T09:00:00-08:00"},
]


def change(local_time, status="OPERATING", wait=None):
    return {
        "time": f"2026-12-27T{local_time}-08:00",
        "status": status,
        "queue": {"STANDBY": {"waitTime": wait}},
    }


def history(*changes, entity_type="ATTRACTION"):
    return {
        "next": None,
        "entities": [{
            "id": "ride", "entityType": entity_type, "history": list(changes),
            "opening": {"status": "OPERATING", "queue": {"STANDBY": {"waitTime": 99}}},
        }],
    }


def waits(*changes):
    """Samples as {local "HH:MM": wait}."""
    frame = backfill.build_samples([history(*changes)], SCHEDULE, [DAY], ZONE)
    local = frame["slot_utc"].dt.tz_convert(ZONE).dt.strftime("%H:%M")
    return {t: None if pd.isna(w) else int(w) for t, w in zip(local, frame["wait_minutes"])}


def test_holds_each_value_until_the_next_change():
    result = waits(change("08:02:00", wait=10), change("08:21:00", wait=25))

    assert result["08:05"] == result["08:20"] == 10
    assert result["08:25"] == result["08:55"] == 25


def test_stops_at_park_closing():
    result = waits(change("08:00:00", wait=10))

    assert min(result) == "08:00"
    assert max(result) == "08:55"


def test_down_ride_has_no_wait():
    result = waits(
        change("08:00:00", wait=10),
        change("08:14:00", status="DOWN", wait=10),
        change("08:31:00", wait=15),
    )

    assert result["08:10"] == 10
    assert result["08:15"] is None
    assert result["08:30"] is None
    assert result["08:35"] == 15


def test_nothing_is_carried_from_overnight():
    # The midnight "opening" state (99) and a 2 am change belong to last night.
    result = waits(change("02:00:00", wait=50), change("08:30:00", wait=10))

    assert min(result) == "08:30"


def test_shows_are_skipped():
    frame = backfill.build_samples(
        [history(change("08:00:00", wait=10), entity_type="SHOW")], SCHEDULE, [DAY], ZONE
    )

    assert frame.empty


def test_closed_park_day_has_no_samples():
    frame = backfill.build_samples([history(change("08:00:00", wait=10))], [], [DAY], ZONE)

    assert frame.empty


def test_running_twice_does_not_duplicate(tmp_path):
    storage = LocalStorage(tmp_path)
    frame = backfill.build_samples([history(change("08:00:00", wait=10))], SCHEDULE, [DAY], ZONE)

    backfill.save_samples(storage, frame)
    backfill.save_samples(storage, frame)

    key = "history/date=2026-12-27/samples.parquet"
    assert storage.list_keys("history/") == [key]
    assert len(backfill.read_samples(storage, key)) == len(frame) == 12


def test_library_output_gives_the_same_samples_as_the_fixture():
    raw = json.loads((FIXTURES / "history.json").read_text(encoding="utf-8"))
    from_library = _parse_raw_history(raw).model_dump(mode="json", by_alias=True)
    hours = [{"date": "2026-12-27", "type": "OPERATING",
              "openingTime": "2026-12-27T08:00:00-08:00",
              "closingTime": "2026-12-28T00:00:00-08:00"}]

    expected = backfill.build_samples([raw], hours, [DAY], ZONE)
    actual = backfill.build_samples([from_library], hours, [DAY], ZONE)

    assert expected["wait_minutes"].notna().sum() > 1000
    pd.testing.assert_frame_equal(actual, expected)
    assert expected["slot_utc"].max() == datetime(2026, 12, 28, 7, 55, tzinfo=UTC)


def test_main_stops_without_a_key(monkeypatch):
    monkeypatch.setenv("PARK_ID", "park")
    monkeypatch.setenv("PARK_TIMEZONE", ZONE)
    monkeypatch.delenv("THEMEPARKS_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="THEMEPARKS_API_KEY"):
        backfill.main()
