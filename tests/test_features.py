import math
from datetime import UTC, datetime, timedelta

from amusequeue.features import FEATURE_NAMES, build_features, index_observations
from amusequeue.normalize import Observation

# 16:00 UTC is 8:00 am at the park, on Monday December 28.
OPENING = datetime(2026, 12, 28, 16, 0, tzinfo=UTC)
ZONE = "America/Los_Angeles"


def at(minutes):
    return OPENING + timedelta(minutes=minutes)


def observation(minutes, wait, source="backfill", ride_id="ride"):
    status = "OPERATING" if wait is not None else "DOWN"
    return Observation(ride_id, at(minutes), status, wait, source)


# One observation every 5 minutes for two hours. The wait equals the minutes
# since opening, so each feature shows exactly which moment it came from.
SERIES = [observation(m, m) for m in range(0, 121, 5)]


def features(observations, minutes, minutes_ahead=30):
    values = build_features(
        index_observations(observations),
        "ride",
        at(minutes),
        minutes_ahead,
        ride_codes={"ride": 7},
        timezone=ZONE,
        max_stale_minutes=10,
    )
    return dict(zip(FEATURE_NAMES, values, strict=True))


def test_all_nine_features_in_order():
    values = features(SERIES, 90)

    assert list(values) == list(FEATURE_NAMES)
    assert values == {
        "ride_code": 7,
        "day_of_week": 0,
        "minute_of_day": 9 * 60 + 30,
        "wait_now": 90,
        "wait_15": 75,
        "wait_30": 60,
        "wait_45": 45,
        "wait_60": 30,
        "minutes_ahead": 30,
    }


def test_values_before_opening_are_missing():
    values = features(SERIES, 20)

    assert values["wait_now"] == 20
    assert values["wait_15"] == 5
    assert all(math.isnan(values[name]) for name in ("wait_30", "wait_45", "wait_60"))


def test_stale_values_are_missing():
    only_opening = [observation(0, 12)]

    assert features(only_opening, 10)["wait_now"] == 12  # exactly 10 minutes old
    assert math.isnan(features(only_opening, 15)["wait_now"])


def test_down_ride_does_not_reuse_an_older_wait():
    series = [observation(0, 12), observation(5, None)]

    assert math.isnan(features(series, 5)["wait_now"])


def test_live_beats_backfill_in_either_order():
    live, backfill = observation(0, 40, source="live"), observation(0, 12)

    assert features([live, backfill], 0)["wait_now"] == 40
    assert features([backfill, live], 0)["wait_now"] == 40


def test_future_data_does_not_change_the_output():
    past = [o for o in SERIES if o.slot_utc <= at(60)]
    changed_future = past + [observation(m, 999) for m in range(65, 121, 5)]

    expected = features(past, 60)

    assert features(SERIES, 60) == expected
    assert features(changed_future, 60) == expected


def test_day_and_time_are_park_local():
    # 07:00 UTC on Tuesday is still 11 pm on Monday at the park.
    values = features(SERIES, 15 * 60)

    assert values["day_of_week"] == 0
    assert values["minute_of_day"] == 23 * 60
