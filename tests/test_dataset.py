import math
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from amusequeue.config import load_settings
from amusequeue.dataset import make_dataset, park_day, split_days

ZONE = "America/Los_Angeles"
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=ZoneInfo(ZONE))
SETTINGS = load_settings({
    "PARK_ID": "park", "PARK_TIMEZONE": ZONE, "THEMEPARKS_API_KEY": "k",
    "TRAIN_DAYS": "10", "VAL_DAYS": "2", "TEST_DAYS": "3",
})


def local(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=ZoneInfo(ZONE))


def observations(extra=()):
    """12 full days (Dec 1-12) plus part of today, 8 pm to 1 am each day."""
    rows = []
    for day in range(1, 14):
        start = local(day, 20)
        for step in range(61):
            slot = start + timedelta(minutes=5 * step)
            if day == 13:
                slot -= timedelta(hours=10)  # this morning
            rows.append(("ride", slot.astimezone(ZoneInfo("UTC")), 10 + step, "live"))
    rows += [(r, slot.astimezone(ZoneInfo("UTC")), wait, "live") for r, slot, wait in extra]
    return pd.DataFrame(rows, columns=["ride_id", "slot_utc", "wait_minutes", "source"])


def test_park_day_ends_at_4am():
    assert park_day(local(2, 3, 55), ZONE) == date(2026, 12, 1)
    assert park_day(local(2, 4, 0), ZONE) == date(2026, 12, 2)


def test_split_takes_the_newest_days_for_test():
    days = [date(2026, 12, n) for n in range(1, 13)]

    train, val, test = split_days(days, 10, 2, 3)

    assert [d.day for d in train] == [3, 4, 5, 6, 7]
    assert [d.day for d in val] == [8, 9]
    assert [d.day for d in test] == [10, 11, 12]


def test_split_needs_a_training_day():
    with pytest.raises(ValueError):
        split_days([date(2026, 12, n) for n in range(1, 6)], 10, 2, 3)


def test_no_training_target_falls_in_validation_or_test_time():
    data = make_dataset(observations(), SETTINGS, NOW)

    def target_times(table):
        return table["slot_utc"] + pd.to_timedelta(table["minutes_ahead"], unit="min")

    assert target_times(data.train).max() < data.val["slot_utc"].min()
    assert target_times(data.val).max() < data.test["slot_utc"].min()
    assert data.test["park_day"].max() == date(2026, 12, 12)  # today is left out


def test_row_has_the_right_target_and_keeps_missing_lags():
    data = make_dataset(observations(), SETTINGS, NOW)
    first = data.train[
        (data.train["slot_utc"] == local(3, 20)) & (data.train["minutes_ahead"] == 30)
    ].iloc[0]

    assert first["wait_now"] == 10
    assert first["target"] == 16  # six slots later
    assert math.isnan(first["wait_15"])


def test_rows_without_wait_now_or_target_are_dropped():
    data = make_dataset(observations(), SETTINGS, NOW)

    assert not data.train[["wait_now", "target"]].isna().any().any()
    # The last slot of a day (1 am) has nothing 15 minutes later.
    assert local(4, 1) not in set(data.train["slot_utc"])


def test_rides_are_chosen_from_training_days_only():
    extra = [("opens-in-test-week", local(11, 12), 30)]

    data = make_dataset(observations(extra), SETTINGS, NOW)

    assert data.ride_codes == {"ride": 0}
